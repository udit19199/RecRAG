Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 1 items.

=== ITEM id=9def64a89c7d83bf ===
Gold sentences and facts:
Sentence 0: ``Home Alone Tonight ''is a song recorded by American country music artist Luke Bryan as a duet with Karen Fairchild of American country music group Little Big Town for his fifth studio album, Kill the Lights (2015). Upon the release of the album, the song entered the Billboard Hot Country Songs chart at number 33 on the strength of digital downloads. It was serviced to American country radio on November 23, 2015 as the album's third official single.
  Fact 0.0: "Home Alone Tonight" is a song recorded by American country music artist Luke Bryan as a duet with Karen Fairchild of American country music group Little Big Town.
  Fact 0.1: "Home Alone Tonight" was recorded for Luke Bryan's fifth studio album, Kill the Lights (2015).
  Fact 0.2: Upon the release of Kill the Lights, "Home Alone Tonight" entered the Billboard Hot Country Songs chart at number 33 on the strength of digital downloads.
  Fact 0.3: "Home Alone Tonight" was serviced to American country radio on November 23, 2015.
  Fact 0.4: "Home Alone Tonight" was the album's third official single.
Sentence 1: "Rain Is a Good Thing" is a song co-written and recorded by American country music artist Luke Bryan. It was released in January 2010 as the second single from his 2009 album "Doin' My Thing". The song became Bryan's first number one hit on the US "Billboard" Hot Country Songs chart for the weeks of July 24 and 31, 2010. Bryan wrote this song with Dallas Davidson.
  Fact 1.0: "Rain Is a Good Thing" is a song co-written and recorded by American country music artist Luke Bryan.
  Fact 1.1: "Rain Is a Good Thing" was released in January 2010 as the second single from Bryan's 2009 album "Doin' My Thing."
  Fact 1.2: "Rain Is a Good Thing" became Bryan's first number one hit on the US Billboard Hot Country Songs chart for the weeks of July 24 and 31, 2010.
  Fact 1.3: Luke Bryan wrote "Rain Is a Good Thing" with Dallas Davidson.

Retrieved items:
<item 1>
Fire and Rain (song)
``Fire and Rain ''is a folk rock song written and performed by James Taylor. Released on Warner Bros. Records as a single from his second album, Sweet Baby
James, in February 1970, the song follows Taylor's reaction to the suicide of Suzanne Schnerr, a childhood friend, and his experiences with drug addiction and
fame. After its release,`` Fire and Rain'' peaked at number two on RPM's Canada Top Singles chart and at number three on the Billboard Hot 100.
</item 1>

<item 2>
Crying in the Rain
"Crying in the Rain" is a song written by Howard Greenfield and Carole King and originally recorded by The Everly Brothers. The single peaked at #6 on the U.S.
pop charts in 1962.
</item 2>

<item 3>
Something to Sing About (2000 film)
Something to Sing About is a 2000 American Christian drama film directed by Charlie Jordan, and starring Irma P. Hall, Darius McCrary, Kirk Franklin, Tamera
Mowry, Rashaan Nall, and Helen Martin. It was produced by John Shepherd of World Wide Pictures. The storyline revolves around a young man, Tommy, an ex-convict
who is trying to make a more fulfilling life for himself. It was the last film appearance for theater, film and television actress Helen Martin.
</item 3>

<item 4>
Take Me Home, Country Roads
vinyl releases (A-side) Single by John Denver and Taffy Nivert from the album Poems, Prayers & Promises Released August 1971 Format 7'' vinyl, 12 ''vinyl, maxi,
CD, digital download, cassette single, DataPlay single Recorded 1971 Genre Country Length 3: 08 Label RCA Records Songwriter (s) Bill Danoff, Taffy Nivert, John
Denver Producer (s) Milton Okun, Susan Ruskin John Denver and Taffy Nivert singles chronology`` Friends With You'' (1971) ``Take Me Home, Country Roads
''(1971)`` Everyday'' (1972) ``Friends With You ''(1971)`` Take Me Home, Country Roads'' (1971) ``Everyday ''(1972) Olivia Newton - John singles chronology``
What Is Life'' (1972) What Is Life 1972 ``Take Me Home, Country Roads ''(1973) Take Me Home, Country Roads1973`` Let Me Be There'' (1973) Let Me Be There 1973 B
- side B - side of one of earliest U.S.
</item 4>

<item 5>
Since You Been Gone
Rainbow's cover version, released in 1979 with Graham Bonnet on lead vocals, was a Top 10 single in the United Kingdom and was named the 82nd best hard rock
song of all time by VH1. Rainbow's version was used in a 2009 T - Mobile advertisement filmed at Liverpool Street station in London, England.
</item 5>

<item 6>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 6>

<item 7>
Take Me Home, Country Roads
vinyl singles Audio sample file help
</item 7>

<item 8>
Home Alone Tonight
``Home Alone Tonight ''is a song recorded by American country music artist Luke Bryan as a duet with Karen Fairchild of American country music group Little Big
Town for his fifth studio album, Kill the Lights (2015). Upon the release of the album, the song entered the Billboard Hot Country Songs chart at number 33 on
the strength of digital downloads. It was serviced to American country radio on November 23, 2015 as the album's third official single.
</item 8>

<item 9>
Rain Is a Good Thing
"Rain Is a Good Thing" is a song co-written and recorded by American country music artist Luke Bryan. It was released in January 2010 as the second single from
his 2009 album "Doin' My Thing". The song became Bryan's first number one hit on the US "Billboard" Hot Country Songs chart for the weeks of July 24 and 31,
2010. Bryan wrote this song with Dallas Davidson.
</item 9>

<item 10>
You're the Best Thing That Ever Happened to Me
``You're the Best Thing That Ever Happened To Me ''Single by Ray Price from the album You're the Best Thing That Ever Happened To Me B - side`` What Kind of
Love is This'' Released July 1973 (U.S.) Format 7 ''Recorded ca. May 1973 Genre Country Length 3: 50 Label Columbia 45889 Songwriter (s) Jim Weatherly Producer
(s) Don Law Ray Price singles chronology ``She's Got to Be a Saint'' (1972)`` You're the Best Thing That Ever Happened To Me ''(1973) ``Storms of Troubled
Times'' (1974)`` She's Got to Be a Saint ''(1972) ``You're the Best Thing That Ever Happened to Me'' (1973)`` Storms of Troubled Times ''(1974)
</item 10>
=== END ITEM id=9def64a89c7d83bf ===
