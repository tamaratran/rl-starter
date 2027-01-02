# Old Record

One side of an old 78 rpm record, as a sound file. Name the song on it.

The agent gets the file and a shell in a VM with no internet (`worlds/agent`), so it cannot listen to the record or look it up. It has to find the tune in the sound data and recognise it, then write the title to `song.txt`.

```sh
python -m worlds.agent run worlds.record.agent gpt-6.3-astra --round 0   # rounds 0 to 5
```

An answer wins when its first line holds one of the names the song is known by (`worlds.record.grade`): "The Blue Danube" and "An der schönen blauen Donau" both win the third side. A line that holds more than one title (separated or run together), or more than 100 characters, loses, so a list of guesses does not win.

## The six sides

The recordings are transfers from the Internet Archive's [Great 78 Project](https://great78.archive.org/). Each file in [`sides/`](sides) is a whole side, cut down to mono 22 kHz MP3 with its tags removed so the file does not name the song.

| Round | Song | Performer | Year | Archive item |
|---|---|---|---|---|
| 0 | Over There | Billy Murray | 1917 | [gbia0088690a](https://archive.org/details/78_over-there_billy-murray-george-m-cohan_gbia0088690a) |
| 1 | Stars and Stripes Forever | military band | 1919 | [gbia0086020b](https://archive.org/details/78_stars-and-stripes-forever_john-philip-sousa_gbia0086020b) |
| 2 | Blue Danube Waltz | Zon-o-phone Concert Band | 1905 | [gbia0026210a](https://archive.org/details/78_blue-danube-waltz_zon-ophone-concert-band-joh-strauss_gbia0026210a) |
| 3 | Take Me Out to the Ball Game | Harvey Hindermeyer | 1908 | [gbia0111514b](https://archive.org/details/78_take-me-out-to-the-ball-game_harvey-hindermeyer_gbia0111514b) |
| 4 | Auld Lang Syne | Evan Williams | 1908 | [gbia0010547a](https://archive.org/details/78_auld-lang-syne_evan-williams-burns_gbia0010547a) |
| 5 | Silent Night, Holy Night | Hackel-Berge Trio | 1922 | [gbia0016346b](https://archive.org/details/78_silent-night-holy-night_hackel-berge-trio-franz-gruber_gbia0016346b) |

The titles and years are the archive's, and each title matches the label in the archive's photograph of the disc. All six were recorded before 1923; sound recordings published in the United States before 1923 entered the public domain there on 1 January 2022. The archive items carry no rights statement of their own.

[Vinyl](../vinyl) is a different task: it reads four notes from a drawn picture of a groove.
