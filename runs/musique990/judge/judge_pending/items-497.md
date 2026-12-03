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

=== ITEM id=e62d37afe7947612 ===
Gold sentences and facts:
Sentence 0: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 0.0: Warner Bros. Records has parent company Warner Music Group.
  Fact 0.1: Warner Bros. Records was founded on March 19, 1958.
  Fact 0.2: Warner Bros. Records was founded 60 years ago.
  Fact 0.3: The founder of Warner Bros. Records is James Conkling.
  Fact 0.4: Warner Bros. Records is self-distributed in the US.
  Fact 0.5: Outside the US, Warner Bros. Records is distributed by WEA International.
  Fact 0.6: Rhino Entertainment Company handles re-issues for Warner Bros. Records.
  Fact 0.7: Warner Bros. Records has a genre listed as various.
  Fact 0.8: Warner Bros. Records has country of origin United States.
  Fact 0.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 0.10: Warner Bros. Records' official website is warnerbrosrecords.com.
Sentence 1: Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson. When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
  Fact 1.0: Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell.
  Fact 1.1: Ain't Living Long Like This was released in 1978.
  Fact 1.2: Ain't Living Long Like This was released by Warner Bros. Records.
  Fact 1.3: Ain't Living Long Like This failed to enter the Top Country Albums chart.
  Fact 1.4: The songs "Elvira", "Baby Better Start Turnin' 'Em Down", and "(Now and Then, There's) A Fool Such as I" were released as singles.
  Fact 1.5: The singles "Elvira", "Baby Better Start Turnin' 'Em Down", and "(Now and Then, There's) A Fool Such as I" all failed to chart within the top 40.
  Fact 1.6: Ain't Living Long Like This is considered one of Rodney Crowell's best and most influential albums.
  Fact 1.7: Brett Hartenbach of Allmusic says Ain't Living Long Like This "not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one of his own or the work of another writer".
  Fact 1.8: Most of the songs on Ain't Living Long Like This were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
  Fact 1.9: When Ain't Living Long Like This was re-released in 2002, the font on the cover was enlarged to make it more legible.
Sentence 2: "Lovin' All Night" is a song written and performed by American country music artist Rodney Crowell. It was released in March 1992 as the first single from his album "Life Is Messy". The song peaked at number 10 on the Billboard Hot Country Singles and Tracks chart.
  Fact 2.0: "Lovin' All Night" is a song written and performed by American country music artist Rodney Crowell.
  Fact 2.1: "Lovin' All Night" was released in March 1992.
  Fact 2.2: "Lovin' All Night" was released as the first single from Rodney Crowell's album "Life Is Messy".
  Fact 2.3: "Lovin' All Night" peaked at number 10 on the Billboard Hot Country Singles and Tracks chart.

Retrieved items:
<item 1>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 1>

<item 2>
Something in the Night
Something in the Night is the ninth studio album, and last until 2005's "All in a Good Time", by American country rock band Pure Prairie League, released in
1981.
</item 2>

<item 3>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 3>

<item 4>
Shawty Lo discography
The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L.
The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
</item 4>

<item 5>
Unmistakably Lou
Unmistakably Lou is an album by American R&B singer Lou Rawls, released in 1977 on the Philadelphia International Records label. It was Rawls' second PIR album
and performed respectably (#14 R&B and #41 pop), although its sales fell well short of his 1976 PIR debut "All Things in Time". Only one single, "See You When I
Git There", was released from the album in the US; alongside "You'll Never Find Another Love Like Mine" and "Lady Love", it remains one of Rawls' best-known PIR
songs. Like its predecessor, "Unmistakably Lou" is a well-regarded album for its mix of high-quality Philadelphia soul songs and other more jazz-influenced
tracks (atypical and distinctive for a PIR production). Rawls won the Grammy Award for Best Male R&B Vocal Performance for the album in 1978.
</item 5>

<item 6>
Ellahy Amen Records
Ellahy Amen Records is an American-French independent avant-garde record label, launched in 2002 by former Pigface member and experimental/avant-garde musician
Leila Bela. The record label is based both in Paris, France and Austin, Texas, United States. Currently, the label has three artists signed to the roster.
</item 6>

<item 7>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 7>

<item 8>
Madonna (entertainer)
The lead single "Give Me All Your Luvin'", featuring guest vocals from Minaj and M.I.A., became Madonna's record-extending 38th top-ten hit on the Billboard Hot
100.
</item 8>

<item 9>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 9>

<item 10>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 10>

<item 11>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 11>

<item 12>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 12>

<item 13>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 13>

<item 14>
Lovin' All Night
"Lovin' All Night" is a song written and performed by American country music artist Rodney Crowell. It was released in March 1992 as the first single from his
album "Life Is Messy". The song peaked at number 10 on the Billboard Hot Country Singles and Tracks chart.
</item 14>

<item 15>
Voices of Wonder
Voices of Wonder aka Voice of Wonder Records was one of the most important rock record labels in Oslo, Norway in the early 1990s. The label was fronted by a
small and intimate record store on Olaf Ryes plass, which in addition to the labels own artists specialized in the English Earache Records and the American Sub
Pop labels.
</item 15>

<item 16>
Good Love (Sheek Louch song)
"Good Love" is a song by American rapper Sheek Louch, released as the first single from his third album "Silverback Gorilla" (2008). The song samples "Tonight
Is The Night" by Betty Wright and was produced by Red Spyda. The song is about him touring and meeting different women but all he is really looking for is "Good
Love". The song was ranked #30 on the www.about.com "Top 100 Rap Songs of 2008".
</item 16>

<item 17>
Lazy Love
"Lazy Love" is a song by American recording artist Ne-Yo, premiere online on May 14, 2012. It officially impacted Urban radio on May 29, 2012 and was released
on June 12, 2012 by Motown Records for purchase as a digital download. It is the first single from his album "R.E.D." The music video for the song premiered on
June 11, 2012. The song peaked at #25 on the "Billboard" Hot R&B/Hip Hop Songs chart. The music video was directed by Diane Martel.
</item 17>

<item 18>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 18>

<item 19>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 19>

<item 20>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 20>

<item 21>
Perfect Night: Live in London
Perfect Night: Live in London is an acoustic live album by Lou Reed recorded during the Meltdown '97 festival. It includes a version of the Velvet Underground's
"I'll Be Your Mirror", originally sung by Nico. The album includes two songs, "Talking Book" and "Into The Divine" from the 1996 play "Time Rocker" Lou's
collaboration with Robert Wilson (direction and design), and Darryl Pinckney (text). The cover photograph was taken by Timothy Greenfield-Sanders. In Australia,
the 2-CD tour edition of Reed's album "Ecstasy" included "Perfect Night" as the second disc.
</item 21>

<item 22>
Wild Thing (Tone Lōc song)
``Wild Thing ''Single by Tone Lōc from the album Lōc - ed After Dark Released January 1989 Recorded Genre Rap rock Length 4: 23 Label Delicious Vinyl Songwriter
(s) Anthony Terrell Smith, Matt Dike, Marvin Young Producer (s) Matt Dike, Michael Ross Tone Lōc singles chronology`` Wild Thing'' (1989) ``Funky Cold Medina
''(1989)`` Wild Thing'' (1989) ``Funky Cold Medina ''(1989)
</item 22>

<item 23>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 23>

<item 24>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 24>

<item 25>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 25>

<item 26>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 26>

<item 27>
I'm Lovin' It (song)
``I'm Lovin 'It ''Single by Justin Timberlake from the album Live From London B - side`` Last Night'' Released November 20, 2003 (2003 - 11 - 20) Format Digital
download maxi single Recorded 2003 Length 3: 42 Label Jive Songwriter (s) Pusha T Pharrell Williams Stars Hollow Andreas Forberger Franco Tortora Producer (s)
The Neptunes Justin Timberlake singles chronology ``Señorita ''(2003)`` I'm Lovin' It'' (2003) ``Signs ''(2005)`` Señorita'' (2003) ``I'm Lovin 'It ''(2003)``
Signs'' (2005)
</item 27>

<item 28>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 28>

<item 29>
I'm Lovin' It (song)
``I'm Lovin 'It ''is a song recorded by American singer - songwriter Justin Timberlake. It was written by Pusha T and produced by The Neptunes.
</item 29>

<item 30>
Hamburg Records
Hamburg Records is a Hamburg, Germany based independent record label and artist management owned by Pyogenesis vocalist Flo V. Schwarz.
</item 30>

<item 31>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 31>

<item 32>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 32>

<item 33>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 33>

<item 34>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 34>

<item 35>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 35>

<item 36>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 36>

<item 37>
Love Sign
"Love Sign" is a song by American musician Prince, from the "1-800-NEW-FUNK" compilation album released by his independent record label NPG Records in 1994.
</item 37>

<item 38>
Select Records
Select Records is an American record label. Among its most popular acts were the Real Roxanne, Chubb Rock, AMG, The Jerky Boys, Kid 'n Play, UTFO, Whistle, and
Gary Private. From 1990 to 1995, it had a distribution deal with Elektra Records and is still distributed by the Warner Music Group's Alternative Distribution
Alliance. It also had a dance-music sub-label called Active Records.
</item 38>

<item 39>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 39>

<item 40>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 40>

<item 41>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 41>

<item 42>
Love King
Love King is the third studio album by American recording artist and producer The-Dream, released June 29, 2010, on Radio Killa Records with distribution by Def
Jam Recordings. He produced the album with Christopher "Tricky" Stewart and Los Da Mystro. It expands on the suite-like production style and lyrical themes of
The-Dream's previous albums. His lyrics are characterized by arrogance and swagger, and deal with traditional R&B themes such as love, sex, money, and
infidelity. "Love King" has been noted by music writers for its layered musical elements and detailed production.
</item 42>

<item 43>
Let There Be Love (1953 Joni James album)
Let There Be Love is Joni James debut album, recorded in 1953 and released by MGM Records at the end of the year. It was released in a four-disc 10-inch 78-rpm
record box, in both a two-disc 7-inch 45-rpm extended-play foldout album and a four-disc 45-rpm regular-play box and on a 10-inch 33⅓-rpm album. The serial
number, 222, coincidentally included James's lucky number, "22," which appeared in many of her record serial numbers all over the world.br
</item 43>

<item 44>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 44>

<item 45>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 45>

<item 46>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 46>

<item 47>
Night Rocker
Night Rocker is the debut studio album by the American actor David Hasselhoff. It was released in January 1985 on Silver Blue Records, produced by record
producer Joel Diamond.
</item 47>

<item 48>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 48>

<item 49>
Asian Man Records
Asian Man Records is a DIY record label run by Mike Park in Monte Sereno, California. Park started a record label and began releasing music in 1989 under the
name Dill Records, with the Asian Man label established May 1996.
</item 49>

<item 50>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 50>
=== END ITEM id=e62d37afe7947612 ===

=== ITEM id=6f09a8f52e7be2e9 ===
Gold sentences and facts:
Sentence 0: She competed for the USSR in the 1980 Summer Olympics held in Moscow, in the Pentathlon where she won the bronze medal behind team mates Nadezhda Tkachenko and Olga Rukavishnikova for a Soviet clean sweep in the last Olympic pentathlon competition, after 1980 the women competed in the heptathlon event instead.
  Fact 0.0: She competed for the USSR in the 1980 Summer Olympics held in Moscow.
  Fact 0.1: She competed in the Pentathlon at the 1980 Summer Olympics.
  Fact 0.2: She won the bronze medal in the Pentathlon behind team mates Nadezhda Tkachenko and Olga Rukavishnikova.
  Fact 0.3: The bronze medal was part of a Soviet clean sweep in the last Olympic pentathlon competition.
  Fact 0.4: After 1980 the women competed in the heptathlon event instead of the pentathlon.
Sentence 1: On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise of the UN".
  Fact 1.0: On 27 June 1950, two days after the KPA invaded, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait.
  Fact 1.1: The Seventh Fleet was dispatched three months before the Chinese entered the war.
  Fact 1.2: The Seventh Fleet was dispatched to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC).
  Fact 1.3: On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea.
  Fact 1.4: Mao said he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan invasion force was reorganized into the PLA North East Frontier Force.
  Fact 1.5: China justified its entry into the war as a response to 'American aggression in the guise of the UN'.
Sentence 2: Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires. Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
  Fact 2.0: Trotsky and others believed that the revolution could only succeed in Russia as part of a world revolution.
  Fact 2.1: Lenin wrote extensively on the matter.
  Fact 2.2: Lenin famously declared that Imperialism was the highest stage of capitalism.
  Fact 2.3: After Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union.
  Fact 2.4: Stalin's 'socialism in one country' created the model for subsequent inward-looking Stalinist states.
  Fact 2.5: Stalin's 'socialism in one country' purged the early Internationalist elements.
  Fact 2.6: The internationalist tendencies of the early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War.
  Fact 2.7: In the late 1950s, in the after-Stalin period called the 'thaw', the new political leader Nikita Khrushchev put even more pressure on Soviet-American relations.
  Fact 2.8: Khrushchev started a new wave of anti-imperialist propaganda.
  Fact 2.9: In his speech on the UN conference in 1960, Khrushchev announced the continuation of the war on imperialism.
  Fact 2.10: In that speech Khrushchev stated that soon the people of different countries will come together and overthrow their imperialist leaders.
  Fact 2.11: Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
  Fact 2.12: Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states.
  Fact 2.13: It has been argued that the USSR practiced colonialism as did other imperial powers.
  Fact 2.14: It has been argued that the USSR was carrying on the old Russian tradition of expansion and control.
  Fact 2.15: Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist facade.
  Fact 2.16: The ideas of imperialism were widely spread in action on the higher levels of government.
  Fact 2.17: Non-Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of Russian imperialism and colonialism.

Retrieved items:
<item 1>
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 1>

<item 2>
Korean War
In April 1950, Stalin gave Kim permission to invade the South under the condition that Mao would agree to send reinforcements if they became needed. Stalin made
it clear that Soviet forces would not openly engage in combat, to avoid a direct war with the Americans. Kim met with Mao in May 1950. Mao was concerned that
the Americans would intervene but agreed to support the North Korean invasion. China desperately needed the economic and military aid promised by the Soviets.
At that time, the Chinese were in the process of demobilizing half of the PLA's 5.6 million soldiers. However, Mao sent more ethnic Korean PLA veterans to Korea
and promised to move an army closer to the Korean border. Once Mao's commitment was secured, preparations for war accelerated.
</item 2>

<item 3>
Korean War
Korea was ruled by Imperial Japan from 1910 until the closing days of World War II. In August 1945, the Soviet Union declared war on Imperial Japan, as a result
of an agreement with the United States, and liberated Korea north of the 38th parallel. U.S. forces subsequently moved into the south. By 1948, as a product of
the Cold War between the Soviet Union and the United States, Korea was split into two regions, with separate governments. Both claimed to be the legitimate
government of all of Korea, and neither accepted the border as permanent. The conflict escalated into open warfare when North Korean forces -- supported by the
Soviet Union and China -- moved into the south on 25 June 1950. On 27 June, the United Nations Security Council authorized the formation and dispatch of UN
forces to Korea to repel what was recognized as a North Korean invasion. Twenty - one countries of the United Nations eventually contributed to the UN force,
with the United States providing 88% of the UN's military personnel.
</item 3>

<item 4>
Korean War
On 25 June 1950, the United Nations Security Council unanimously condemned the North Korean invasion of the Republic of Korea, with UN Security Council
Resolution 82. The Soviet Union, a veto-wielding power, had boycotted the Council meetings since January 1950, protesting that the Republic of China (Taiwan),
not the People's Republic of China, held a permanent seat in the UN Security Council. After debating the matter, the Security Council, on 27 June 1950,
published Resolution 83 recommending member states provide military assistance to the Republic of Korea. On 27 June President Truman ordered U.S. air and sea
forces to help the South Korean regime. On 4 July the Soviet Deputy Foreign Minister accused the United States of starting armed intervention on behalf of South
Korea.
</item 4>

<item 5>
Korean War
A major consideration was the possible Soviet reaction in the event that the US intervened. The Truman administration was fretful that a war in Korea was a
diversionary assault that would escalate to a general war in Europe once the United States committed in Korea. At the same time, "[t]here was no suggestion from
anyone that the United Nations or the United States could back away from [the conflict]". Yugoslavia–a possible Soviet target because of the Tito-Stalin
Split—was vital to the defense of Italy and Greece, and the country was first on the list of the National Security Council's post-North Korea invasion list of
"chief danger spots". Truman believed if aggression went unchecked a chain reaction would be initiated that would marginalize the United Nations and encourage
Communist aggression elsewhere. The UN Security Council approved the use of force to help the South Koreans and the US immediately began using what air and
naval forces that were in the area to that end. The Administration still refrained from committing on the ground because some advisers believed the North
Koreans could be stopped by air and naval power alone.
</item 5>

<item 6>
Korean War
On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet
to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with
the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan
invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise
of the UN".
</item 6>

<item 7>
Imperialism
Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued
that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued
that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in
action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai,
considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
</item 7>

<item 8>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 8>

<item 9>
Zhdanov Doctrine
The Zhdanov Doctrine (also called Zhdanovism or Zhdanovshchina; ) was a Soviet cultural doctrine developed by Central Committee secretary Andrei Zhdanov in
1946. It proposed that the world was divided into two camps: the "imperialistic", headed by the United States; and "democratic", headed by the Soviet Union. The
main principle of the Zhdanov doctrine was often summarized by the phrase "The only conflict that is possible in Soviet culture is the conflict between good and
best". Zhdanovism soon became a Soviet cultural policy, meaning that Soviet artists, writers and intelligentsia in general had to conform to the party line in
their creative works. Under this policy, artists who failed to comply with the government's wishes risked persecution. The policy remained in effect until the
death of Joseph Stalin in 1953.
</item 9>

<item 10>
Korean War
The Chinese intervention in late October 1950 bolstered the Korean People's Air Force (KPAF) of North Korea with the MiG-15, one of the world's most advanced
jet fighters. The fast, heavily armed MiG outflew first-generation UN jets such as the F-80 (United States Air Force) and Gloster Meteors (Royal Australian Air
Force), posing a real threat to B-29 Superfortress bombers even under fighter escort. Fearful of confronting the United States directly, the Soviet Union denied
involvement of their personnel in anything other than an advisory role, but air combat quickly resulted in Soviet pilots dropping their code signals and
speaking over the wireless in Russian. This known direct Soviet participation was a casus belli that the UN Command deliberately overlooked, lest the war for
the Korean peninsula expand to include the Soviet Union, and potentially escalate into atomic warfare.
</item 10>
=== END ITEM id=6f09a8f52e7be2e9 ===

=== ITEM id=789ff3529437e634 ===
Gold sentences and facts:
Sentence 0: The Carnival of Malmedy is locally called Cwarmê. Even if Malmedy is located in the east Belgium, near the German-speaking area, the Cwarmê is a pure walloon and Latin carnival. The celebration takes place during 4 days before the Shrove Tuesday. The Cwarmê Sunday is the most important and insteresting to see. All the old traditional costumes parade in the street. The Cwarmê is a "street carnival" and is not only a parade. People who are disguised pass through the crowd and perform a part of the traditional costume they wear. The famous traditional costumes at the Cwarmê of Malmedy are the Haguète, the Longuès-Brèsses and the Long-Né.
  Fact 0.0: The Carnival of Malmedy is locally called Cwarmê.
  Fact 0.1: Malmedy is located in east Belgium.
  Fact 0.2: Malmedy is near the German-speaking area.
  Fact 0.3: The Cwarmê is a pure Walloon carnival.
  Fact 0.4: The Cwarmê is a pure Latin carnival.
  Fact 0.5: The celebration takes place during 4 days before Shrove Tuesday.
  Fact 0.6: Cwarmê Sunday is the most important day of the Cwarmê.
  Fact 0.7: Cwarmê Sunday is interesting to see.
  Fact 0.8: All the old traditional costumes parade in the street.
  Fact 0.9: The Cwarmê is a 'street carnival'.
  Fact 0.10: The Cwarmê is not only a parade.
  Fact 0.11: People who are disguised pass through the crowd.
  Fact 0.12: People who are disguised perform a part of the traditional costume they wear.
  Fact 0.13: The famous traditional costumes at the Cwarmê of Malmedy are the Haguète.
  Fact 0.14: The famous traditional costumes at the Cwarmê of Malmedy are the Longuès-Brèsses.
  Fact 0.15: The famous traditional costumes at the Cwarmê of Malmedy are the Long-Né.
Sentence 1: Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to Hildegard.
  Fact 1.0: Rotrude, also referred to as Hruodrud or Hruodhaid, was a Frankish princess.
  Fact 1.1: Rotrude lived from 775/778 to 6 June 810.
  Fact 1.2: Rotrude was the second daughter of Charlemagne.
  Fact 1.3: Rotrude was the daughter of Charlemagne from his marriage to Hildegard.
Sentence 2: Guido Maus (born 5 November 1964, Malmedy) is a Belgian-born gallery owner, gallerist, curator, and long-time collector of contemporary art currently living and working in Birmingham, Alabama.
  Fact 2.0: Guido Maus was born on 5 November 1964 in Malmedy.
  Fact 2.1: Guido Maus is a Belgian-born gallery owner.
  Fact 2.2: Guido Maus is a gallerist.
  Fact 2.3: Guido Maus is a curator.
  Fact 2.4: Guido Maus is a long-time collector of contemporary art.
  Fact 2.5: Guido Maus currently lives and works in Birmingham, Alabama.
Sentence 3: Charlemagne's court in Aachen was the centre of the cultural revival sometimes referred to as the "Carolingian Renaissance". Literacy increased, as did development in the arts, architecture and jurisprudence, as well as liturgical and scriptural studies. The English monk Alcuin (d. 804) was invited to Aachen and brought the education available in the monasteries of Northumbria. Charlemagne's chancery—or writing office—made use of a new script today known as Carolingian minuscule,[M] allowing a common writing style that advanced communication across much of Europe. Charlemagne sponsored changes in church liturgy, imposing the Roman form of church service on his domains, as well as the Gregorian chant in liturgical music for the churches. An important activity for scholars during this period was the copying, correcting, and dissemination of basic works on religious and secular topics, with the aim of encouraging learning. New works on religious topics and schoolbooks were also produced. Grammarians of the period modified the Latin language, changing it from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government. By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.
  Fact 3.0: Charlemagne's court in Aachen was the centre of a cultural revival sometimes referred to as the 'Carolingian Renaissance'.
  Fact 3.1: Literacy increased at Charlemagne's court.
  Fact 3.2: Development in the arts, architecture and jurisprudence increased at Charlemagne's court.
  Fact 3.3: Liturgical and scriptural studies increased at Charlemagne's court.
  Fact 3.4: The English monk Alcuin (d. 804) was invited to Aachen.
  Fact 3.5: Alcuin brought the education available in the monasteries of Northumbria to Aachen.
  Fact 3.6: Charlemagne's chancery made use of a new script known today as Carolingian minuscule.
  Fact 3.7: Carolingian minuscule allowed a common writing style that advanced communication across much of Europe.
  Fact 3.8: Charlemagne sponsored changes in church liturgy.
  Fact 3.9: Charlemagne imposed the Roman form of church service on his domains.
  Fact 3.10: Charlemagne sponsored the use of Gregorian chant in liturgical music for the churches.
  Fact 3.11: An important activity for scholars in this period was the copying, correcting, and dissemination of basic works on religious and secular topics.
  Fact 3.12: The aim of the copying, correcting, and dissemination of works was encouraging learning.
  Fact 3.13: New works on religious topics were produced in this period.
  Fact 3.14: Schoolbooks were produced in this period.
  Fact 3.15: Grammarians of the period modified the Latin language.
  Fact 3.16: Grammarians changed Latin from the Classical Latin of the Roman Empire into a more flexible form to fit the needs of the church and government.
  Fact 3.17: By the reign of Charlemagne, the language had so diverged from the classical that it was later called Medieval Latin.

Retrieved items:
<item 1>
Carnival
Some Belgian cities hold Carnivals during Lent. One of the best-known is Stavelot, where the Carnival de la Laetare takes place on Laetare Sunday, the fourth
Sunday of Lent. The participants include the Blancs-Moussis, who dress in white, carry long red noses and parade through town attacking bystanders with confetti
and dried pig bladders. The town of Halle also celebrates on Laetare Sunday. Belgium's oldest parade is the Carnival Parade of Maaseik, also held on Laetare
Sunday, which originated in 1865.
</item 1>

<item 2>
Rotrude
Rotrude (or sometimes referred to as Hruodrud/Hruodhaid) (775/778 – 6 June 810) was a Frankish princess, the second daughter of Charlemagne from his marriage to
Hildegard.
</item 2>

<item 3>
Richard Grelling
Richard Grelling was born in Berlin, at that time the capital of Prussia. He studied law but after finishing his studies worked as a writer and dramatist.
</item 3>

<item 4>
Manon Gropius
Alma Manon Gropius (October 5, 1916 – April 22, 1935) was the daughter of the architect Walter Gropius and the composer and diarist Alma Mahler and the
stepdaughter of the novelist and poet Franz Werfel. She is a "Randfigur" (peripheral person) whose importance lies in her key relationships to major figures: a
muse who inspired the composer Alban Berg as well as Werfel and the Nobel Prize-winning writer Elias Canetti. Manon Gropius is most often cited as the "angel"
and dedicatee of Berg's Violin Concerto (1935).
</item 4>

<item 5>
Carantania
In 828, Carantania finally became a margraviate of the Carolingian Empire. The local princes were deposed for following the anti-Frankish rebellion of the Lower
Pannonian prince Ljudevit Posavski and replaced by a Germanic (primarily Bavarian) ascendancy. By the 843 Treaty of Verdun, it passed into the hands of Louis
the German (804–876) who, according to the "Annales Fuldenses" (863), gave the title of a "prefect of the Carantanians" ("praelatus Carantanis") to his eldest
son Carloman. In 887 Arnulf of Carinthia (850–899), a grandson of Louis the German, assumed his title of King of the East Franks and became the first Duke of
Carinthia.
</item 5>

<item 6>
Children of the Street
Children of the Street (German: Kinder der Straße) is a 1929 German silent film directed by Carl Boese and starring Lissy Arna, Heinrich George and Rudolf
Biebrach.
</item 6>

<item 7>
Reinhold Conrad Muschler
Reinhold Conrad Muschler aka Reno Muschler (9 August 1882 Berlin – 10 December 1957 Berlin), was a German botanist, explorer and writer, who worked on the
taxonomy of North African flora. He travelled extensively with Ernest Friedrich Gilg (1867–1933) and carried out a revision of the flora of Patagonia. His
parents were both well-known singers at the Court Opera in Berlin.
</item 7>

<item 8>
Heinrich Gross (rabbi)
Heinrich Gross, writing also as Henri Gross (born Szenicz, Hungarian Kingdom, now Senica, Slovakia, November 6, 1835; died 1910), was a German rabbi. He was a
pupil in rabbinical literature of Judah Aszod.
</item 8>

<item 9>
Carnival
In Argentina, the most representative Carnival performed is the so-called Murga, although other famous Carnivals, more like Brazil's, are held in Argentine
Mesopotamia and the North-East. Gualeguaychú in the east of Entre Ríos province is the most important Carnival city and has one of the largest parades. It
adopts a musical background similar to Brazilian or Uruguayan Carnival. Corrientes is another city with a Carnival tradition. Chamame is a popular musical
style. In all major cities and many towns throughout the country, Carnival is celebrated.
</item 9>

<item 10>
Mart Stam
His style of design has been classified as New Objectivity, an art movement formed during the depression in 1920's Germany, as a counter-movement and an out
growth of Expressionism.
</item 10>

<item 11>
Germans
Pan-Germanism's origins began in the early 19th century following the Napoleonic Wars. The wars launched a new movement that was born in France itself during
the French Revolution. Nationalism during the 19th century threatened the old aristocratic regimes. Many ethnic groups of Central and Eastern Europe had been
divided for centuries, ruled over by the old Monarchies of the Romanovs and the Habsburgs. Germans, for the most part, had been a loose and disunited people
since the Reformation when the Holy Roman Empire was shattered into a patchwork of states. The new German nationalists, mostly young reformers such as Johann
Tillmann of East Prussia, sought to unite all the German-speaking and ethnic-German (Volksdeutsche) people.
</item 11>

<item 12>
Volksbühne
The Volksbühne was built during the years 1913 to 1914 and was designed by Oskar Kaufmann, with integrated sculpture by Franz Metzner. It opened on December 30,
1914 and has its origin in an organization known as the "Freie Volksbühne" ("Free People's Theater") founded in 1890 by Bruno Wille and Wilhelm Bölsche, which
sketched out the vision for a theater "of the people" in 1892. The goal of the organization was to promote the naturalist plays of the day at prices accessible
to the common worker. The original slogan inscribed on the edifice was "Die Kunst dem Volke" ("Art to the people"). During World War II, the theatre was heavily
damaged like much of the rest of Berlin. From 1950 to 1954, it was rebuilt according to the design of architect Hans Richter.
</item 12>

<item 13>
Germans
By the Middle Ages, large numbers of Jews lived in the Holy Roman Empire and had assimilated into German culture, including many Jews who had previously
assimilated into French culture and had spoken a mixed Judeo-French language. Upon assimilating into German culture, the Jewish German peoples incorporated
major parts of the German language and elements of other European languages into a mixed language known as Yiddish. However tolerance and assimilation of Jews
in German society suddenly ended during the Crusades with many Jews being forcefully expelled from Germany and Western Yiddish disappeared as a language in
Germany over the centuries, with German Jewish people fully adopting the German language.
</item 13>

<item 14>
Sprachgitter
Sprachgitter is a 1959 German-language poetry collection by Paul Celan, published by S. Fischer Verlag. It was translated to English by Joachim Groschel in 1971
as Speech-Grille, and as Language Mesh by Michael Hamburger in 1988.
</item 14>

<item 15>
Dialect
The Low German varieties spoken in Germany are often counted among the German dialects. This reflects the modern situation where they are roofed by standard
German. This is different from the situation in the Middle Ages when Low German had strong tendencies towards an ausbau language.
</item 15>

<item 16>
Trotta (film)
Trotta is a 1971 West German film directed by Johannes Schaaf. It is based on the 1938 novel "Die Kapuzinergruft" ("The Emperor's Tomb") by Austrian author
Joseph Roth. It was chosen as West Germany's official submission to the 45th Academy Awards for Best Foreign Language Film, but did not manage to receive a
nomination. It was also entered into the 1972 Cannes Film Festival.
</item 16>

<item 17>
Guido Maus
Guido Maus (born 5 November 1964, Malmedy) is a Belgian-born gallery owner, gallerist, curator, and long-time collector of contemporary art currently living and
working in Birmingham, Alabama.
</item 17>

<item 18>
History of Germany
The concept of Germany as a distinct region in central Europe can be traced to Roman commander Julius Caesar, who referred to the unconquered area east of the
Rhine as Germania, thus distinguishing it from Gaul (France), which he had conquered. The victory of the Germanic tribes in the Battle of the Teutoburg Forest
(AD 9) prevented annexation by the Roman Empire, although the Roman provinces of Germania Superior and Germania Inferior were established along the Rhine.
Following the Fall of the Western Roman Empire, the Franks conquered the other West Germanic tribes. When the Frankish Empire was divided among Charlemagne's
heirs in 843, the eastern part became East Francia. In 962, Otto I became the first emperor of the Holy Roman Empire, the medieval German state.
</item 18>

<item 19>
Tjaarke Maas
Tjaarke Maas started to paint since her early childhood, in Tasmania, Australia, where her family had immigrated from the Netherlands. At the age of 17 she came
back to Europe and went to Willem de Kooning Academy in Rotterdam, and later continued her studies in New York, where she was introduced to the art of icon
painting. The Russian sacred art, literature and philosophy greatly influenced Maas' life and work.
</item 19>

<item 20>
Carnival
The Carnival of Malmedy is locally called Cwarmê. Even if Malmedy is located in the east Belgium, near the German-speaking area, the Cwarmê is a pure walloon
and Latin carnival. The celebration takes place during 4 days before the Shrove Tuesday. The Cwarmê Sunday is the most important and insteresting to see. All
the old traditional costumes parade in the street. The Cwarmê is a "street carnival" and is not only a parade. People who are disguised pass through the crowd
and perform a part of the traditional costume they wear. The famous traditional costumes at the Cwarmê of Malmedy are the Haguète, the Longuès-Brèsses and the
Long-Né.
</item 20>
=== END ITEM id=789ff3529437e634 ===
