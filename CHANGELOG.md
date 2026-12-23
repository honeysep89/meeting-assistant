# Changelog

## [0.6.0] - 2026-12-23

### Microsoft Teams only
- New choice in the list on the Live tab: **Microsoft Teams only (follows the Teams mute button)**. The app remembers it.
- When you mute yourself in Teams, the app stops listening to your microphone. When you unmute, it listens again. Voices
  in your room are no longer written down while you are muted.
- Computer sound is recorded only while Teams itself is playing, so a video or music on its own is left out.
- The app uses the microphone and headset that Teams uses, also when you change them during the call.
- When the speaker is muted in Windows, the others are not recorded either.
- A line on the Live tab always shows whether the app hears you. If it cannot see the mute button, it keeps your
  microphone off and says so.
- Works with the Teams desktop app set to English (Arabic is untested). Do not minimise the meeting window; other windows may cover it.

## [0.5.0] - 2026-12-22

### My voice
- Teach the app your voice once: press the green line on the Live tab, type your name and talk for 20 seconds. From then
  on your lines are marked **(me)** in every meeting, live and afterwards.
- **This is me** on a speaker does the same from a meeting you already have.
- Add the other ways people call you (for example `Ali, علي`), so tasks given to you by name are found.

### Tasks
- The minutes now start with **My tasks**: what you have to do, who asked for it, and the deadline.
- Below that, **Tasks by person** shows who has to do what. Word, PDF and Excel have both lists too.
- When you rename "Speaker 2" to Ahmed after the meeting, his name is corrected in the summary and tasks as well.

### Recordings
- The audio of every meeting is now saved, encrypted, only on this PC (about 60 MB an hour). You can turn it off in
  Settings.
- New **Recordings** tab: a list of your meetings with their audio. Listen, jump to any moment, reduce background noise
  while listening, save the audio as a normal file, or delete it.
- **Analyze** listens to the whole recording again, finds out how many people spoke and who said what, and writes a
  separate summary with the tasks of each person. It can remove background noise first, for noisy recordings. Your live transcript and minutes in History are not changed.
- The first Analyze downloads two small models (8 MB). After that it works offline.

### Speakers
- Fixed: after a meeting, one wrongly assigned line could give a person's name to somebody else.
- In a recording of only a minute or two, a second person is no longer counted as the first one.
- Deadlines such as "next Sunday" now get the right date.

## [0.4.2] - 2026-12-22

### Recording
- Fixed: if the microphone chosen in Settings was not connected (for example a Bluetooth headset that is switched off),
  the meeting recorded nothing. The app now uses the Windows default microphone and tells you so.
- An orange warning stays on screen while the microphone is not working or is completely silent.
- If a headset disconnects during a meeting, the app continues with the Windows default microphone. In Teams and Zoom
  meetings the other people are still recorded even when no microphone works.
- Computer audio is no longer confused with the microphone of a headset that has the same name.

### Conversation
- Fixed: no Arabic voice when a part of the app was missing after installing by hand.
- If the chosen loudspeaker or headset is not connected, the translation plays on the Windows default one.

### Installation
- The app checks its own parts when it opens and offers to install what is missing. Updates do the same.

## [0.4.1] - 2026-12-22

### Updates
- Fixed: if the update address in Settings was empty, the app never found new versions. It now fills in the right
  address by itself.
- The app looks for a new version every time it opens, instead of once a day, so a release is offered the same day.

## [0.4.0] - 2026-12-22

### Conversation: two-way voice translation
- New **Conversation** tab for talking face to face with an Arabic speaker. Speak Urdu or English and the other person
  hears Arabic. They speak Arabic and you hear English or Urdu (your choice, and you can change it while talking).
- The app detects who is talking from the language. In a noisy place you can fix it with **Me** or **Other person**.
- Both people see the conversation as large text, each in their own language.
- You can send your translation to one device (for example your headset) and the Arabic to another (a loudspeaker).
- The microphone is paused while a translation plays, so the app does not translate its own voice. Turn this off if you
  both use headphones or a speakerphone with echo cancellation. **Stop voice** (or Esc) cuts a translation short.
- Conversations are kept in History as text, like meetings. You can turn that off.
- The first time you press Start, the app downloads the voices (about 200 MB). After that it works offline.
- Urdu is no longer lost when the speech model mistakes it for Hindi.

## [0.3.0] - 2026-12-21

### Outlook calendar
- New **📅 Calendar** button on the Live tab. It lists today's meetings from your Outlook calendar. Pick one to fill in
  the title and link the recording to it.
- If you leave the title empty, the app uses the calendar meeting that is on right now (or starts within 15 minutes)
  automatically. The line under the title shows which meeting will be used.
- When you rename a speaker, the invited people are offered as names to pick from (you can still type any name).
- The minutes are told who organised the meeting and who was invited, so action items get real names more often.
- Word, PDF and Excel exports show an "Invited" line. History search also finds meetings by invitee name.
- Works with the classic Outlook desktop app, with no sign-in and no internet. With the "new Outlook" or without Outlook
  the button simply reports that no meetings were found. Turn it off in Settings if you prefer.

## [0.2.0] - 2026-12-21

### Speakers
- Far fewer duplicate speakers. In tests on real recordings, 4–5 people were found as about 5 speakers instead of 15–17.
- New **People** box on the Live tab: type how many people are in the meeting (or leave it on Auto).
  The app then never creates more speakers than that.
- After every meeting, all voices are grouped again using the whole meeting. Tiny "speakers" with one or two
  short lines are merged into the closest real speaker. Names you gave are kept.
- **Play voice**: hear a few seconds of any speaker before you rename them (Live tab, and History → Speakers…).
- **Re-group speakers** for a finished meeting, with or without a number of people (History → Speakers…).

### Audio devices
- **Refresh devices** button in Settings. The lists also refresh each time you open Settings, so Bluetooth
  headsets connected after the app started now appear.

### Updates
- The app can check for, download and install new versions from GitHub (Settings → Updates).
  Your meetings, settings, voices and models are kept. After an update, "What's new" is shown once.

## [0.1.0] - 2026-12-20
- First version: live Arabic/English transcription, translation to English and Urdu, subtitles, speaker
  detection, AI minutes with Ollama, encrypted searchable history, Word/PDF/Excel export.
