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

This file has 3 items.

=== ITEM id=f173bfdff3794195 ===
Gold sentences and facts:
Sentence 0: Night Rocker is the debut studio album by the American actor David Hasselhoff. It was released in January 1985 on Silver Blue Records, produced by record producer Joel Diamond.
  Fact 0.0: Night Rocker is the debut studio album by David Hasselhoff.
  Fact 0.1: David Hasselhoff is an American actor.
  Fact 0.2: Night Rocker was released in January 1985 on Silver Blue Records.
  Fact 0.3: Night Rocker was produced by record producer Joel Diamond.
Sentence 1: Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless. An original character since the show's inception, the role was played by William Gray Espy from March 26, 1973 to July 1975, and David Hasselhoff from 1975 to May 1982. Espy briefly reprised the character from February 28, 2003 to March 5, 2003, and Hasselhoff briefly reprised the role from June 15 -- 21, 2010.
  Fact 1.0: Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless.
  Fact 1.1: Snapper Foster has been an original character since the show's inception.
  Fact 1.2: William Gray Espy played Snapper Foster from March 26, 1973 to July 1975.
  Fact 1.3: David Hasselhoff played Snapper Foster from 1975 to May 1982.
  Fact 1.4: William Gray Espy briefly reprised Snapper Foster from February 28, 2003 to March 5, 2003.
  Fact 1.5: David Hasselhoff briefly reprised Snapper Foster from June 15 to 21, 2010.

Retrieved items:
<item 1>
Michael Baldwin
Michael Baldwin is a fictional character from the CBS soap opera "The Young and the Restless". The role is portrayed by Christian LeBlanc, originally from
November 26, 1991 to July 7, 1993, and again since April 25, 1997.
</item 1>

<item 2>
Robert Adamson (actor)
Robert Gillespie Adamson IV (born July 11, 1985) is an American actor. He has portrayed the roles of Phil Sanders on the television series Hollywood Heights and
Charles Antoni on Lincoln Heights. He currently stars as Noah Newman on The Young and the Restless.
</item 2>

<item 3>
Scotty Grainger
Scott ``Scotty ''Grainger, Jr. is a fictional character from the CBS soap opera The Young and the Restless. He was played by actor Blair Redford from July 2005
until January 2006. In January 2017, Soap Opera Digest announced that Daniel Hall had been recast in the role.
</item 3>

<item 4>
List of The Young and the Restless cast members
The Young and the Restless is an American television soap opera, created by William J. Bell and Lee Phillip Bell for CBS. It first aired on March 26, 1973. The
longest - running current cast member is Doug Davidson, who has portrayed private investigator Paul Williams since May 23, 1978. Jeanne Cooper, who portrayed
the soap opera's matriarch Katherine Chancellor, holds the record for the series' longest - running cast member, airing from November 1973 until her death in
May 2013. Melody Thomas Scott and Eric Braeden, who portray Nikki and Victor Newman, are the second and third longest - running cast members, having joined in
February 1979 and February 1980, respectively. Kate Linder has portrayed Esther Valentine since April 1982, and rounds out the series' top four longest -
running cast members. The following list is of cast members who are currently on the show: both main and recurring members, as well as those who are debuting,
departing or returning from the series.
</item 4>

<item 5>
Snapper Foster
Snapper Foster is a fictional character on the CBS daytime soap opera The Young and the Restless. An original character since the show's inception, the role was
played by William Gray Espy from March 26, 1973 to July 1975, and David Hasselhoff from 1975 to May 1982. Espy briefly reprised the character from February 28,
2003 to March 5, 2003, and Hasselhoff briefly reprised the role from June 15 -- 21, 2010.
</item 5>

<item 6>
Night Rocker
Night Rocker is the debut studio album by the American actor David Hasselhoff. It was released in January 1985 on Silver Blue Records, produced by record
producer Joel Diamond.
</item 6>

<item 7>
Marla Adams
Marla Adams (born August 28, 1938; Ocean City, New Jersey) is an American television actress, best known for her roles as Belle Clemens on The Secret Storm,
from 1968 to 1974, and as Dina Abbott Mergeron on The Young and the Restless. As Belle Clemens, she was the show's reigning villainess for the last years of its
run, stopping at almost nothing to destroy the life of the show's leading heroine, Amy Ames. Like Vicky and Dorian later on One Life to Live, the two rivals
were at one time related through marriage. As Dina Abbott on The Young and the Restless from 1983 to 1986, in 1991 and again in 1996, she caused major
disruptions in the lives of her three children and ex-husband John Abbott and his wife Jill. She reprised her role as Dina for three episodes on The Young and
the Restless in 2008 when Katharine Chancellor was presumed dead. In May 2017, Adams returned to The Young and the Restless. The following March, Adams'
performance garnered her an Emmy Nomination for Best Supporting Actress.
</item 7>

<item 8>
Jess Walton
Jess Walton (born February 18, 1949) is an American actress, best known for her role as Jill Abbott on the CBS soap opera, The Young and the Restless.
</item 8>

<item 9>
Beau Kazer
Beau Kazer (May 22, 1951 -- December 30, 2014) was a Canadian actor who worked primarily on television. He was best known for his recurring role as Brock
Reynolds on the American soap opera The Young and the Restless.
</item 9>

<item 10>
The Young and the Restless
The Young and the Restless (often abbreviated as Y&R) is an American television soap opera created by William J. Bell and Lee Phillip Bell for CBS. The show is
set in a fictionalized version of Genoa City, Wisconsin. First broadcast on March 26, 1973, "The Young and the Restless" was originally broadcast as half-hour
episodes, five times a week. The show expanded to one-hour episodes on February 4, 1980. In 2006, the series began airing encore episodes weeknights on SOAPnet
until 2013, when it moved to TVGN (now Pop). As of July 1, 2013, Pop still airs the encore episodes on weeknights. The series is also syndicated
internationally.
</item 10>
=== END ITEM id=f173bfdff3794195 ===

=== ITEM id=eaa867af84d7f643 ===
Gold sentences and facts:
Sentence 0: ``Turn Me On ''Single by Norah Jones from the album First Sessions / Come Away with Me Released 2003 Format CD single Recorded 2002 Genre Jazz, pop Length 2: 34 Label Blue Note Songwriter (s) John D. Loudermilk Producer (s) Lee Alexander, Norah Jones Norah Jones singles chronology`` Come Away with Me'' (2003) ``Turn Me On ''(2003)`` Sunrise'' (2004) ``Come Away with Me ''(2003)`` Turn Me On'' (2004) ``Sunrise ''(2004)
  Fact 0.0: "Turn Me On" is a single by Norah Jones from the album "First Sessions / Come Away with Me".
  Fact 0.1: "Turn Me On" was released in 2003 in CD single format.
  Fact 0.2: "Turn Me On" was recorded in 2002.
  Fact 0.3: "Turn Me On" is in the jazz and pop genres.
  Fact 0.4: "Turn Me On" has a length of 2:34.
  Fact 0.5: "Turn Me On" was released on the Blue Note label.
  Fact 0.6: "Turn Me On" was written by John D. Loudermilk.
  Fact 0.7: "Turn Me On" was produced by Lee Alexander and Norah Jones.
  Fact 0.8: The Norah Jones singles chronology lists "Come Away with Me" (2003), "Turn Me On" (2003), "Sunrise" (2004), "Come Away with Me" (2003), "Turn Me On" (2004) and "Sunrise" (2004).
Sentence 1: "Feelin' the Same Way" is a name of a song by Norah Jones released on her debut album "Come Away with Me". It was written by the songwriter Lee Alexander. The song charted at number 72 on the UK Singles Chart, but it was not as successful as its successor, "Come Away with Me". The song was the second single released from "Come Away with Me".
  Fact 1.0: "Feelin' the Same Way" is a song by Norah Jones.
  Fact 1.1: "Feelin' the Same Way" was released on Norah Jones's debut album "Come Away with Me".
  Fact 1.2: "Feelin' the Same Way" was written by the songwriter Lee Alexander.
  Fact 1.3: "Feelin' the Same Way" charted at number 72 on the UK Singles Chart.
  Fact 1.4: "Feelin' the Same Way" was not as successful as its successor, "Come Away with Me".
  Fact 1.5: "Feelin' the Same Way" was the second single released from "Come Away with Me".

Retrieved items:
<item 1>
Feelin' the Same Way
"Feelin' the Same Way" is a name of a song by Norah Jones released on her debut album "Come Away with Me". It was written by the songwriter Lee Alexander. The
song charted at number 72 on the UK Singles Chart, but it was not as successful as its successor, "Come Away with Me". The song was the second single released
from "Come Away with Me".
</item 1>

<item 2>
Turn Around (5, 4, 3, 2, 1)
"Turn Around (5, 4, 3, 2, 1)" is a song by American rapper Flo Rida from his third studio album, "Only One Flo (Part 1)". It was released as the second single
on 8 November 2010 in the United States. The song contains samples of "Din Daa Daa" by German dance singer George Kranz, and "Oh Yeah" by Swiss electronica band
Yello. It debuted at number 98 on the "Billboard" Hot 100 and was featured prominently in the closing credits of "The Hangover Part II". It was the second such
use of a Flo Rida song in the closing credits of a film from "The Hangover" franchise—the first was "Right Round", which also featured DJ Frank E and was used
in the closing credits of "The Hangover".
</item 2>

<item 3>
I Got a Feelin' (Billy Currington song)
"I Got a Feelin'" is a song co-written and recorded by American country music singer Billy Currington. It was released in January 2004 as the second and final
single from his 2003 self-titled debut album. The song peaked at number 5 on the U.S. "Billboard" Hot Country Songs chart in mid-2004. It also reached number 50
on the "Billboard" Hot 100. Currington wrote this song with Casey Beathard and Carson Chamberlain.
</item 3>

<item 4>
Followin' a Feelin'
Followin' a Feelin' is the third studio album by Australian country music artist Sherrié Austin. It was released in 2001 by WE Records and peaked at No. 43 on
the "Billboard" Top Country Albums chart. The album's only charted single was a cover of Dolly Parton's "Jolene". Austin's version of the song reached No. 55 on
the Hot Country Songs charts in July 2001.
</item 4>

<item 5>
Turn Me On (Mark Dinning song)
``Turn Me On ''Single by Norah Jones from the album First Sessions / Come Away with Me Released 2003 Format CD single Recorded 2002 Genre Jazz, pop Length 2: 34
Label Blue Note Songwriter (s) John D. Loudermilk Producer (s) Lee Alexander, Norah Jones Norah Jones singles chronology`` Come Away with Me'' (2003) ``Turn Me
On ''(2003)`` Sunrise'' (2004) ``Come Away with Me ''(2003)`` Turn Me On'' (2004) ``Sunrise ''(2004)
</item 5>

<item 6>
Feelin' Stronger Every Day
"Feelin' Stronger Every Day" is a song written by Peter Cetera and James Pankow for the group Chicago and recorded for their album "Chicago VI" (1973). The
first single released from that album, it reached #10 on the U.S. "Billboard" Hot 100.
</item 6>

<item 7>
This Is What It Feels Like
``This Is What It Feels Like ''is a song by Dutch DJ and record producer Armin van Buuren. It features the vocals from Canadian singer and songwriter Trevor
Guthrie. The song was released in the Netherlands by Armada Music as a digital download on 29 April 2013 as the second single from van Buuren's fifth studio
album Intense. It became a top 10 hit in ten countries. In the Netherlands, the song peaked at number 3 on the Dutch Top 40.`` This Is What It Feels Like''
became van Buuren's first top 10 hit in the United Kingdom, peaking at number 6 on the UK Singles Chart.
</item 7>

<item 8>
I'm Lovin' It (song)
``I'm Lovin 'It ''is a song recorded by American singer - songwriter Justin Timberlake. It was written by Pusha T and produced by The Neptunes.
</item 8>

<item 9>
I'm Feelin' U
In May 2007, "I'm Feelin' U" was released also on single on Soulfuric Recordings with four remixes, of which one was produced also by Ron Carroll. The rest
three were mixed by DJ Fudge and Brian Tappert.
</item 9>

<item 10>
I Feel Lucky
"I Feel Lucky" is a song co-written and recorded by American country artist Mary Chapin Carpenter. It was released in May 1992 as the first single from the
album "Come On Come On". The song reached number 4 on the "Billboard" Hot Country Singles & Tracks chart. The Chipettes recorded a cover of this song for the
1992 album "Chipmunks in Low Places". It was written by Carpenter and Don Schlitz.
</item 10>
=== END ITEM id=eaa867af84d7f643 ===

=== ITEM id=37be2c8869ebd53f ===
Gold sentences and facts:
Sentence 0: The group contained renowned artists such as Laura Knight (who kept a studio in the village with her husband and fellow painter Harold Knight), Frederick W. Jackson, Edward E. Anderson, Joseph R. Bagshawe, Thomas Barrett and James W. Booth.
  Fact 0.0: The group contained renowned artists such as Laura Knight.
  Fact 0.1: Laura Knight kept a studio in the village with her husband and fellow painter Harold Knight.
  Fact 0.2: The group contained Frederick W. Jackson.
  Fact 0.3: The group contained Edward E. Anderson.
  Fact 0.4: The group contained Joseph R. Bagshawe.
  Fact 0.5: The group contained Thomas Barrett.
  Fact 0.6: The group contained James W. Booth.
Sentence 1: Ruby Loftus Screwing a Breech Ring is a 1943 painting by the British painter Laura Knight depicting a young woman, Ruby Loftus (1921–2004), working at an industrial lathe as part of the British war effort in World War II. The painting was commissioned by the War Artists' Advisory Committee (WAAC), and is now part of the Imperial War Museum's art collection. The painting brought instant fame to Loftus, and has been likened to the American figure of "Rosie the Riveter".
  Fact 1.0: Ruby Loftus Screwing a Breech Ring is a 1943 painting by the British painter Laura Knight.
  Fact 1.1: The painting depicts a young woman, Ruby Loftus (1921–2004), working at an industrial lathe as part of the British war effort in World War II.
  Fact 1.2: The painting was commissioned by the War Artists' Advisory Committee (WAAC).
  Fact 1.3: The painting is now part of the Imperial War Museum's art collection.
  Fact 1.4: The painting brought instant fame to Loftus.
  Fact 1.5: The painting has been likened to the American figure of 'Rosie the Riveter'.

Retrieved items:
<item 1>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 1>

<item 2>
Susan Banks
Kristen's attempt to force Susan into giving the child back ends with the death of Susan's identical sister, Penelope Kent. Fearing she'll be charged with
murder, Kristen pretends to be Susan and is forced to marry Susan's boyfriend, Edmund Crumb (Adam Caine). In the meantime, ``Susan ''and Edmund go on a
honeymoon and Laura is arrested for Kristen's murder. Edmund admits to Kristen's`` murder'' and they soon run into the real Susan who explains that Kristen sold
her into a harem; it is then revealed that the dead person was Susan's other sibling, Penelope Kent. To get revenge against Kristen, Susan exchanges her freedom
for Kristen to be sold to the harem.
</item 2>

<item 3>
Olivia Mariamne Devenish
Olivia Mariamne Devenish (16 February 1771 – 26 November 1814), was the spouse of Thomas Stamford Raffles, vice governor of Java (1811–1816), from 1805 to 1814.
A memorial monument was erected to her memory in the botanical garden of Buitenzorg (Bogor).
</item 3>

<item 4>
Alice Clere
Alice Clere (died 1538) was the daughter of Sir William Boleyn and his wife Margaret Ormond (otherwise Butler), the daughter and co-heiress of Thomas Butler,
7th Earl of Ormond. Alice was thus the sister of Thomas Boleyn, 1st Earl of Wiltshire, and the aunt of King Henry VIII's second Queen, Anne Boleyn.
</item 4>

<item 5>
Ruby Loftus Screwing a Breech Ring
Ruby Loftus Screwing a Breech Ring is a 1943 painting by the British painter Laura Knight depicting a young woman, Ruby Loftus (1921–2004), working at an
industrial lathe as part of the British war effort in World War II. The painting was commissioned by the War Artists' Advisory Committee (WAAC), and is now part
of the Imperial War Museum's art collection. The painting brought instant fame to Loftus, and has been likened to the American figure of "Rosie the Riveter".
</item 5>

<item 6>
Barney Stinson
Barney Stinson is one of five main characters on How I Met Your Mother. He is a manipulative, oversexed businessman in his thirties who always wears a suit,
likes women with ``daddy issues ''and is frequently willing to offer his (sometimes hypocritical) opinion. Throughout the earlier seasons, Barney is a huge
womanizer, and has been described as a`` high - functioning sociopath'' by his best friend, Ted Mosby (Josh Radnor). Barney has a plethora of strategies and
rules designed to meet women, sleep with them, and discard them. Through several seasons of the show, four (4) of the main characters are couples, as Ted began
dating Robin Scherbatsky (Cobie Smulders) and Ted's roommate Marshall Eriksen (Jason Segel) becomes engaged and later married to Lily Aldrin (Alyson Hannigan).
This leaves Barney the only single character, and, according to Harris, Barney is ``resentful ''that the other characters have paired up. Later on, in season 5,
he dates Robin. They end up breaking up not long after, once they both realize they are making one another miserable.
</item 6>

<item 7>
One Thrilling Night
The newlywed country bumpkins from Connecticut, Mr. and Mrs. Horace Jason (John Beal and Wanda McKay), check into the Hotel Clarke in New York City, prepared to
spend their first night together as a married couple. It is also their first and last night before Horace joins the Army.
</item 7>

<item 8>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 8>

<item 9>
The Lord of the G-Strings: The Femaleship of the String
The Lord of the G-Strings: The Femaleship of the String is a 2003 American made for cable erotic film written and directed by Terry M. West. It is based on the
novel "The Lord of the Rings" by J. R. R. Tolkien.
</item 9>

<item 10>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 10>
=== END ITEM id=37be2c8869ebd53f ===
