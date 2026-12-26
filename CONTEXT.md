# Speak Isolation

Recovers speech from a recording: a known copy of the music in it is removed, and AI cleans up the rest.

## Language

**Mix**:
A recording containing speech together with music, noise or both.
_Avoid_: Mixed file, master, source

**Reference**:
A copy of only the music or room tone heard in the Mix. Optional: without music there is none.
_Avoid_: Music file, backing track, instrumental

**Place**:
A stretch of the Mix where the Reference plays without a cut. Several Places mean it repeats.
_Avoid_: Section, loop, segment

**Residual**:
What remains of the Mix after the Reference is removed; ideally only speech. Without a Reference it equals the Mix.
_Avoid_: Output, isolated speech, vocals

**Clean Residual**:
A Residual that has also been through AI speech cleanup, intended for publishing.
_Avoid_: Final, enhanced, denoised file

**Isolation**:
How far the listener has moved from the Mix (0) through the Residual (50) to the Clean Residual (100). Without a Reference, straight from Mix to Clean Residual.
_Avoid_: Strength, amount, gain

**Export**:
The single audio result saved at the chosen Isolation.
_Avoid_: Output, render

**Transcript**:
The words spoken in the Clean Residual, as a series of Cues.
_Avoid_: Text, captions, transcription

**Cue**:
A short piece of a Transcript with a start and end time, sized to fit as one subtitle.
_Avoid_: Segment, line, caption

**Digital Mix**:
A Mix where the music was added electronically and never passed through air.
_Avoid_: Line mix, clean mix

**Acoustic Mix**:
A Mix where the music was played from speakers and picked up by a microphone, coloured by the room.
_Avoid_: Live mix, room recording

## Relationships

- A **Mix** with a **Reference** is either a **Digital Mix** or an **Acoustic Mix**
- A **Mix** has at most one **Reference**, which plays in one or more **Places**
- Removing the **Reference** from a **Mix** yields one **Residual**
- Each **Residual** has one **Clean Residual**
- An **Export** is made from one **Mix** at one **Isolation**
- A **Transcript** is made from one **Clean Residual** and consists of many **Cues**
