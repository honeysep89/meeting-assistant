"""Windows side of teams.py: Teams audio sessions (Core Audio) and its microphone button (UI Automation).

Each reader is created and used on one thread.
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from ctypes import HRESULT, POINTER, byref, c_float, c_int, c_uint32, c_void_p, wintypes

from .teams import TeamsSession, is_mic_button

_import_lock = threading.Lock()


def _init_com() -> None:
    """COM for this thread. comtypes initialises the importing thread too, and must choose the same mode."""
    with _import_lock:
        old = getattr(sys, "coinit_flags", None)
        sys.coinit_flags = 0    # COINIT_MULTITHREADED
        try:
            import comtypes
            comtypes.CoInitializeEx(0)
        finally:
            if old is None:
                del sys.coinit_flags
            else:
                sys.coinit_flags = old


# ---------------------------------------------------------------------- processes
class _ProcessEntry(ctypes.Structure):
    _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("pid", wintypes.DWORD),
                ("heap", ctypes.c_size_t), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD),
                ("name", wintypes.WCHAR * 260)]


TEAMS = ("ms-teams.exe", "teams.exe")
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
_kernel32.CreateToolhelp32Snapshot.argtypes = (wintypes.DWORD, wintypes.DWORD)
_kernel32.Process32FirstW.argtypes = _kernel32.Process32NextW.argtypes = (wintypes.HANDLE, POINTER(_ProcessEntry))
_kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)


def teams_pids() -> set[int]:
    """Teams and every process it started (the meeting runs in its WebView2 children)."""
    snap = _kernel32.CreateToolhelp32Snapshot(2, 0)     # TH32CS_SNAPPROCESS
    if snap == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    parents, found = {}, set()
    try:
        e = _ProcessEntry(dwSize=ctypes.sizeof(_ProcessEntry))
        ok = _kernel32.Process32FirstW(snap, byref(e))
        while ok:
            parents[e.pid] = e.parent
            if e.name.lower() in TEAMS:
                found.add(e.pid)
            ok = _kernel32.Process32NextW(snap, byref(e))
    finally:
        _kernel32.CloseHandle(snap)
    while more := {p for p, parent in parents.items() if parent in found and p not in found} if found else set():
        found |= more
    return found


# ---------------------------------------------------------------------- audio sessions
def _interfaces():
    from comtypes import COMMETHOD, GUID, IUnknown

    def iface(name, iid, methods, base=IUnknown):
        """``methods``: (name, *argument types). Methods the app never calls are listed without arguments."""
        return type(name, (base,), {"_iid_": GUID(iid), "_methods_": [
            COMMETHOD([], HRESULT, m[0], *((["in"], t) for t in m[1:])) for m in methods]})

    def p(t):
        return POINTER(t)

    dw = wintypes.DWORD
    ns = {}
    ns["Meter"] = iface("IAudioMeterInformation", "{C02216F6-8C67-4B5B-9D00-D008E73E0064}",
                        [("GetPeakValue", p(c_float))])
    ns["Volume"] = iface("ISimpleAudioVolume", "{87CE5498-68D6-44E5-9215-6DA47EF883D8}", [
        ("SetMasterVolume",), ("GetMasterVolume", p(c_float)), ("SetMute",), ("GetMute", p(wintypes.BOOL))])
    ns["DeviceVolume"] = iface("IAudioEndpointVolume", "{5CDF2C82-841E-4546-9722-0CF74078229A}", [
        *((n,) for n in ("RegisterControlChangeNotify", "UnregisterControlChangeNotify", "GetChannelCount",
                         "SetMasterVolumeLevel", "SetMasterVolumeLevelScalar", "GetMasterVolumeLevel",
                         "GetMasterVolumeLevelScalar", "SetChannelVolumeLevel", "SetChannelVolumeLevelScalar",
                         "GetChannelVolumeLevel", "GetChannelVolumeLevelScalar", "SetMute")),
        ("GetMute", p(wintypes.BOOL))])
    control = iface("IAudioSessionControl", "{F4B1A599-7266-4319-A8CA-E70ACB11E8CD}", [
        ("GetState", p(c_int)), *((n,) for n in (
            "GetDisplayName", "SetDisplayName", "GetIconPath", "SetIconPath", "GetGroupingParam",
            "SetGroupingParam", "RegisterAudioSessionNotification", "UnregisterAudioSessionNotification"))])
    ns["Control2"] = iface("IAudioSessionControl2", "{BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D}", [
        ("GetSessionIdentifier",), ("GetSessionInstanceIdentifier",), ("GetProcessId", p(dw))], control)
    sessions = iface("IAudioSessionEnumerator", "{E2F5BB11-0570-40CA-ACDD-3AA01277DEE8}", [
        ("GetCount", p(c_int)), ("GetSession", c_int, p(p(control)))])
    ns["Manager"] = iface("IAudioSessionManager2", "{77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F}", [
        ("GetAudioSessionControl",), ("GetSimpleAudioVolume",), ("GetSessionEnumerator", p(p(sessions)))])
    device = iface("IMMDevice", "{D666063F-1587-4E43-81F1-B948E807363F}", [
        ("Activate", p(GUID), dw, c_void_p, p(c_void_p)), ("OpenPropertyStore",), ("GetId", p(c_void_p))])
    devices = iface("IMMDeviceCollection", "{0BD7A1BE-7A1A-44DB-8397-CC5392387B5E}", [
        ("GetCount", p(c_uint32)), ("Item", c_uint32, p(p(device)))])
    ns["Enumerator"] = iface("IMMDeviceEnumerator", "{A95664D2-9614-4F35-A746-DE8DB63617E6}", [
        ("EnumAudioEndpoints", c_int, dw, p(p(devices)))])
    ns.update(Sessions=sessions, Control=control, Device=device, Devices=devices)
    return ns


class SoundReader:
    """Finds the sessions once a second and reads their level every time."""

    REFRESH_S = 1.0

    def __init__(self):
        _init_com()
        import comtypes
        from comtypes import GUID, client
        self._error = comtypes.COMError
        self.i = _interfaces()
        self._enum = client.CreateObject(GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}"),
                                         interface=self.i["Enumerator"])
        self._found: list[tuple] = []
        self._next = 0.0

    def _activate(self, device, name: str):
        out = c_void_p()
        device.Activate(byref(self.i[name]._iid_), 23, None, byref(out))    # CLSCTX_ALL
        return ctypes.cast(out, POINTER(self.i[name]))

    def _find(self) -> list[tuple]:
        pids, found = teams_pids(), []
        if not pids:
            return found
        for flow in (0, 1):     # speakers, microphones
            devices = POINTER(self.i["Devices"])()
            self._enum.EnumAudioEndpoints(flow, 1, byref(devices))      # DEVICE_STATE_ACTIVE
            n = c_uint32()
            devices.GetCount(byref(n))
            for k in range(n.value):
                try:
                    device = POINTER(self.i["Device"])()
                    devices.Item(k, byref(device))
                    found += self._teams_sessions(device, flow == 0, pids)
                except self._error:     # unplugged while it was read
                    continue
        return found

    def _teams_sessions(self, device, output: bool, pids: set[int]) -> list[tuple]:
        text = c_void_p()
        device.GetId(byref(text))
        device_id = ctypes.wstring_at(text.value)
        ctypes.windll.ole32.CoTaskMemFree(text)
        sessions = POINTER(self.i["Sessions"])()
        self._activate(device, "Manager").GetSessionEnumerator(byref(sessions))
        n, out, device_volume = c_int(), [], None
        sessions.GetCount(byref(n))
        for k in range(n.value):
            control = POINTER(self.i["Control"])()
            sessions.GetSession(k, byref(control))
            pid = wintypes.DWORD()
            control.QueryInterface(self.i["Control2"]).GetProcessId(byref(pid))
            if pid.value in pids:
                device_volume = device_volume or self._activate(device, "DeviceVolume")
                out.append((output, device_id, control, control.QueryInterface(self.i["Meter"]),
                            control.QueryInterface(self.i["Volume"]), device_volume))
        return out

    def read(self) -> list[TeamsSession]:
        if time.monotonic() >= self._next:
            self._found = self._find()
            self._next = time.monotonic() + self.REFRESH_S
        out = []
        for output, device_id, control, meter, volume, device_volume in self._found:
            state, peak, level = c_int(), c_float(), c_float()
            muted, device_muted = wintypes.BOOL(), wintypes.BOOL()
            try:
                control.GetState(byref(state))
                meter.GetPeakValue(byref(peak))
                volume.GetMasterVolume(byref(level))
                volume.GetMute(byref(muted))
                device_volume.GetMute(byref(device_muted))
            except self._error:         # the device or the session is gone; look again
                self._next = 0.0
                continue
            out.append(TeamsSession(output, device_id, state.value == 1, peak.value,
                                    bool(muted.value or device_muted.value or level.value == 0)))
        return out


# ---------------------------------------------------------------------- the microphone button
class ButtonReader:
    """Reads the names of the microphone buttons in the Teams windows. Usually one, none outside a meeting."""

    NAME_SEARCH_S = 2.0     # searching by name is slow, so not on every reading

    def __init__(self):
        _init_com()
        import comtypes
        from comtypes import client
        client.GetModule("UIAutomationCore.dll")
        from comtypes.gen import UIAutomationClient as uia
        self.uia, self._error = uia, comtypes.COMError
        self._auto = client.CreateObject(uia.CUIAutomation, interface=uia.IUIAutomation)
        button = self._auto.CreatePropertyCondition(uia.UIA_ControlTypePropertyId, uia.UIA_ButtonControlTypeId)
        self._by_id = self._auto.CreatePropertyCondition(uia.UIA_AutomationIdPropertyId, "microphone-button")
        self._buttons = button
        self._cache = self._auto.CreateCacheRequest()
        self._cache.AddProperty(uia.UIA_NamePropertyId)
        self._next_search = 0.0
        self._by_name: list[str] = []

    @staticmethod
    def _windows(pids: set[int]) -> list[int]:
        user32, found = ctypes.windll.user32, []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def each(hwnd, _):
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), byref(pid))
            # a minimised window can go on showing the old state of its button
            if pid.value in pids and user32.IsWindowVisible(wintypes.HWND(hwnd)) and \
                    not user32.IsIconic(wintypes.HWND(hwnd)):
                found.append(hwnd)
            return True
        user32.EnumWindows(each, 0)
        return found

    def _names(self, windows: list[int], condition) -> list[str]:
        out = []
        for hwnd in windows:
            try:
                hits = self._auto.ElementFromHandle(hwnd).FindAllBuildCache(
                    self.uia.TreeScope_Descendants, condition, self._cache)
                out += [hits.GetElement(k).CachedName or "" for k in range(hits.Length)]
            except (self._error, ValueError):   # the window closed, or it has no such button (null result)
                continue
        return out

    def read(self) -> list[str]:
        pids = teams_pids()
        windows = self._windows(pids) if pids else []
        if names := [n for n in self._names(windows, self._by_id) if n]:
            self._by_name = []
            return names
        if time.monotonic() >= self._next_search:       # a smaller Teams window may use another id
            self._by_name = [n for n in self._names(windows, self._buttons) if is_mic_button(n)]
            self._next_search = time.monotonic() + self.NAME_SEARCH_S
        return self._by_name
