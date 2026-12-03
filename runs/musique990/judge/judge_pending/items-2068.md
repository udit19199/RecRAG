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

This file has 2 items.

=== ITEM id=94b813fa7efba27c ===
Gold sentences and facts:
Sentence 0: Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self - distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location Burbank, California, U.S. Official website warnerbrosrecords.com
  Fact 0.0: Warner Bros. Records has the parent company Warner Music Group.
  Fact 0.1: Warner Bros. Records was founded on March 19, 1958.
  Fact 0.2: Warner Bros. Records was founded 60 years ago.
  Fact 0.3: Warner Bros. Records was founded by James Conkling.
  Fact 0.4: Warner Bros. Records is self-distributed in the US.
  Fact 0.5: Warner Bros. Records is distributed outside the US by WEA International.
  Fact 0.6: Warner Bros. Records re-issues are distributed by Rhino Entertainment Company.
  Fact 0.7: Warner Bros. Records has the genre listed as various.
  Fact 0.8: Warner Bros. Records has country of origin United States.
  Fact 0.9: Warner Bros. Records is located in Burbank, California, U.S.
  Fact 0.10: Warner Bros. Records has the official website warnerbrosrecords.com.
Sentence 1: "Just Got Started Lovin' You" is a song co-written and recorded by American country music artist James Otto. It was released in July 2007 as the first single from his album "Sunset Man". On the Hot Country Songs chart dated for May 17, 2008, the song has also become Otto's first (and to date, his only) number-one hit. The song was also the number one song on Billboard's year-end 2008 Hot Country Songs chart.
  Fact 1.0: 'Just Got Started Lovin' You' is a song.
  Fact 1.1: 'Just Got Started Lovin' You' was co-written by American country music artist James Otto.
  Fact 1.2: 'Just Got Started Lovin' You' was recorded by American country music artist James Otto.
  Fact 1.3: 'Just Got Started Lovin' You' was released in July 2007.
  Fact 1.4: 'Just Got Started Lovin' You' was released as the first single from the album 'Sunset Man'.
  Fact 1.5: On the Hot Country Songs chart dated May 17, 2008, 'Just Got Started Lovin' You' reached number one.
  Fact 1.6: 'Just Got Started Lovin' You' is James Otto's first number-one hit.
  Fact 1.7: 'Just Got Started Lovin' You' is James Otto's only number-one hit to date.
  Fact 1.8: 'Just Got Started Lovin' You' was the number one song on Billboard's year-end 2008 Hot Country Songs chart.
Sentence 2: Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
  Fact 2.0: Sunset Man is the second studio album from American country music singer James Otto.
  Fact 2.1: Sunset Man was released April 8, 2008.
  Fact 2.2: Sunset Man was released on Warner Bros. Records.
  Fact 2.3: The lead-off single from Sunset Man is 'Just Got Started Lovin' You'.
  Fact 2.4: 'Just Got Started Lovin' You' reached number one on the Billboard Hot Country Songs charts in May 2008.
  Fact 2.5: 'For You' was a single from Sunset Man.
  Fact 2.6: 'These Are the Good Ole Days' was a single from Sunset Man.
  Fact 2.7: 'For You' peaked in the mid-30s.
  Fact 2.8: 'These Are the Good Ole Days' peaked in the mid-30s.
  Fact 2.9: As of May 2010, Sunset Man has sold 389,000 according to Nielsen SoundScan.

Retrieved items:
<item 1>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 1>

<item 2>
Post-punk
During the initial punk era, a variety of entrepreneurs interested in local punk-influenced music scenes began founding independent record labels, including
Rough Trade (founded by record shop owner Geoff Travis) and Factory (founded by Manchester-based television personality Tony Wilson). By 1977, groups began
pointedly pursuing methods of releasing music independently , an idea disseminated in particular by the Buzzcocks' release of their Spiral Scratch EP on their
own label as well as the self-released 1977 singles of Desperate Bicycles. These DIY imperatives would help form the production and distribution infrastructure
of post-punk and the indie music scene that later blossomed in the mid-1980s.
</item 2>

<item 3>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 3>

<item 4>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 4>

<item 5>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 5>

<item 6>
Hux Records
Hux Records is a British record label based in England, which was launched in 1998. They specialise in releasing old material, especially in unreleased BBC
recordings such as John Peel Sessions and BBC Radio 1 concerts. Hux has gained a reputation as an excellent independent record label, offering an eclectic
selection of classic archive recordings. Hux has also re-released recordings by such artists as Malcolm Morley's Sam Apple Pie and Help Yourself; and Man's
debut album, which was recorded in 1976 but not released latterly (the master tapes were lost and only discovered recently).
</item 6>

<item 7>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 7>

<item 8>
Let the Jukebox Keep On Playing
"Let the Jukebox Keep On Playing" is a 1955 country song written by Carl Perkins. It was released on October 22, 1955 by Sun Records as a 78 and 45 single, 224,
b/w "Gone, Gone, Gone". The song was a follow-up to "Turn Around", released on Flip.
</item 8>

<item 9>
Tantalizingly Hot
Tantalizingly Hot is the sixth album by American recording artist Stephanie Mills, released in 1982 and was produced by James Mtume & Reggie Lucas and Ashford &
Simpson. It was her first release, by default, on Casablanca Records. In 1981, oil magnate and industrialist Marvin Davis (1925–2004) and financier Marc Rich
(1934–2013) bought Twentieth Century-Fox Film Corporation, which owned her previous label, 20th Century-Fox Records, for a grand total of $703 million.
</item 9>

<item 10>
Wild Thing (Tone Lōc song)
``Wild Thing ''Single by Tone Lōc from the album Lōc - ed After Dark Released January 1989 Recorded Genre Rap rock Length 4: 23 Label Delicious Vinyl Songwriter
(s) Anthony Terrell Smith, Matt Dike, Marvin Young Producer (s) Matt Dike, Michael Ross Tone Lōc singles chronology`` Wild Thing'' (1989) ``Funky Cold Medina
''(1989)`` Wild Thing'' (1989) ``Funky Cold Medina ''(1989)
</item 10>

<item 11>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 11>

<item 12>
Let There Be Love (1953 Joni James album)
Let There Be Love is Joni James debut album, recorded in 1953 and released by MGM Records at the end of the year. It was released in a four-disc 10-inch 78-rpm
record box, in both a two-disc 7-inch 45-rpm extended-play foldout album and a four-disc 45-rpm regular-play box and on a 10-inch 33⅓-rpm album. The serial
number, 222, coincidentally included James's lucky number, "22," which appeared in many of her record serial numbers all over the world.br
</item 12>

<item 13>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 13>

<item 14>
Aretha Franklin
After turning 18, Franklin confided to her father that she aspired to follow Sam Cooke to record pop music. Serving as her manager, C.L. agreed to the move and
helped to produce a two - song demo that soon was brought to the attention of Columbia Records, who agreed to sign her in 1960. Franklin was signed as a ``five
- percent artist ''. During this period, Franklin would be coached by choreographer Cholly Atkins to prepare for her pop performances. Before signing with
Columbia, Sam Cooke tried to persuade Franklin's father to have his label, RCA sign Franklin. He had also been courted by local record label owner Berry Gordy
to sign Franklin and her elder sister Erma to his Tamla label. Franklin's father felt the label was not established enough yet. Franklin's first Columbia
single,`` Today I Sing the Blues'', was issued in September 1960 and later reached the top ten of the Hot Rhythm & Blues Sellers chart.
</item 14>

<item 15>
Happiness Is You
Happiness Is You is the 24th album by country singer Johnny Cash, released on Columbia Records in 1966 (see 1966 in music). It contains, among others, "Guess
Things Happen That Way", a re-recording of one of Cash's earliest Sun songs. The record reached No. 10 on the Country charts. The LP was originally to be titled
"That's What You Get For Lovin' Me", taking its title from the Gordon Lightfoot tune included in the album, and promo copies and some early commercial pressings
show this title on the label.
</item 15>

<item 16>
Equity Music Group
Equity Music Group was an American country music record label founded in 2003 by singer Clint Black. The label was distributed by Koch Entertainment (now E1
Entertainment).
</item 16>

<item 17>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 17>

<item 18>
Lil Durk
Due to the popularity of ``L's Anthem ''and its follow - up single,`` Dis Ai n't What U Want'' in 2013, Durk accepted a joint venture deal with his collective
Only the Family and Def Jam Recordings.
</item 18>

<item 19>
Followin' a Feelin'
Followin' a Feelin' is the third studio album by Australian country music artist Sherrié Austin. It was released in 2001 by WE Records and peaked at No. 43 on
the "Billboard" Top Country Albums chart. The album's only charted single was a cover of Dolly Parton's "Jolene". Austin's version of the song reached No. 55 on
the Hot Country Songs charts in July 2001.
</item 19>

<item 20>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 20>

<item 21>
Beyoncé
Beyoncé's first solo recording was a feature on Jay - Z's ``'03 Bonnie & Clyde ''that was released in October 2002, peaking at number four on the U.S. Billboard
Hot 100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo
efforts. The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead
single,`` Crazy in Love'', featuring Jay - Z, became Beyoncé's first number - one single as a solo artist in the US. The single ``Baby Boy ''also reached number
one, and singles,`` Me, Myself and I'' and ``Naughty Girl '', both reached the top - five.
</item 21>

<item 22>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 22>

<item 23>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 23>

<item 24>
Lazy Love
"Lazy Love" is a song by American recording artist Ne-Yo, premiere online on May 14, 2012. It officially impacted Urban radio on May 29, 2012 and was released
on June 12, 2012 by Motown Records for purchase as a digital download. It is the first single from his album "R.E.D." The music video for the song premiered on
June 11, 2012. The song peaked at #25 on the "Billboard" Hot R&B/Hip Hop Songs chart. The music video was directed by Diane Martel.
</item 24>

<item 25>
We Got Hood Love
"We Got Hood Love" (or simply "Hood Love") is a song performed by American R&B recording artist Mary J. Blige and features American singer Trey Songz. It was
released as the third American (fourth overall) and last single from her ninth studio album, "Stronger with Each Tear". The song was originally sung with Blige
& Johnta Austin.
</item 25>

<item 26>
I'm Not Lisa
``I'm Not Lisa ''is a country music song written and recorded by American country artist Jessi Colter. It was released as a single on January 16, 1975, by
Capitol Records.`` I'm Not Lisa'' would become Colter's first major hit as a solo artist.
</item 26>

<item 27>
Mamie Smith
On February 14, 1920, Smith recorded "That Thing Called Love" and "You Can't Keep a Good Man Down" for Okeh Records, in New York City, after African-American
songwriter and bandleader Perry Bradford persuaded Fred Hagar to break the color barrier in black music recording. Okeh records would go on to record many
iconic songs by black musicians. Although this was the first recording by a black blues singer, the backing musicians were all white. Hagar had received threats
from Northern and Southern pressure groups saying they would boycott the company if he recorded a black singer. Despite these threats the record was a
commercial success and opened the door for more black musicians to record.
</item 27>

<item 28>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 28>

<item 29>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 29>

<item 30>
Beyoncé
The album earned Beyoncé a then record - tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance
for`` Dangerously in Love 2'', Best R&B Song and Best Rap / Sung Collaboration for ``Crazy in Love '', and Best R&B Performance by a Duo or Group with Vocals
for`` The Closer I Get to You'' with Luther Vandross. During the ceremony, she performed with Prince.
</item 30>

<item 31>
Sony Music
Wallerstein, who was promoted at the end of 1947 from president to chairman of the record company, restored Columbia's status as a leading record company and
spearheaded the successful introduction of the long playing (LP) record before he retired as Columbia's chairman in 1951. James Conkling then became head of
Columbia Records. Also in 1951, Columbia severed its ties with the EMI-owned record label of the same name and began a UK distribution deal with Philips
Records, whereas Okeh Records continued to be distributed by EMI on the Columbia label.
</item 31>

<item 32>
Three Gut Records
Three Gut Records was a Guelph, Ontario, Canada based independent record label. It was founded in 1999 by Lisa Moran and Tyler Clarke Burke as a vehicle for
releasing albums by their friends; it became an influential player in Canadian music with the breakout success of the Constantines' self-titled 2001 release on
the label. Three Gut releases were distributed by Outside Music.
</item 32>

<item 33>
Just Don't Want to Be Lonely
``Just Do n't Want to Be Lonely ''is a song written by Bobby Eli, John Freeman and Vinnie Barrett, originally recorded in 1973 by Ronnie Dyson and popularized
internationally by The Main Ingredient. Dyson's version reached No. 60 in the US Pop chart, No. 30 Adult Contemporary, and No. 29 in the US R&B chart. Its
flipside was`` Point of No Return,'' a song written by Tom Bell & Linda Creed.
</item 33>

<item 34>
Just Be Free
Just Be Free is a demo album released by Warlock Records featuring music recorded by American singer Christina Aguilera. After finishing her run on "The New
Mickey Mouse Club", a then fifteen-year-old Aguilera began recording the album with New Jersey-based producers Roberts Alleca and Michael Brown. The pair gave
Aguilera the opportunity to use a recording studio and presented her with demo music with the understanding that they could use the material for their own
purpose, but also claiming they would not commercially release the recordings. Musically, the album consisted of dance style tracks as well as ballads, and saw
Aguilera performing in Spanish language songs. The record was conceived to showcase Aguilera's vocals in an effort to reach out to record labels, a venture
which actually backfired after the recordings were not very well received among critics. Six years after the completion of the album and Aguilera had achieved
mainstream success, Brown and Allecca released the record and "Just Be Free" has sold over 128,000 copies in the United States.
</item 34>

<item 35>
Up Where We Belong
``Up Where We Belong ''is a song written by Jack Nitzsche, Buffy Sainte - Marie and Will Jennings that was recorded by Joe Cocker and Jennifer Warnes for the
1982 film An Officer and a Gentleman. It reached record stores in July of that year to coincide with the release of the film. The song is about the belief that
love can withstand the struggles of a relationship and make it stronger.
</item 35>

<item 36>
Shawty Lo discography
The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L.
The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
</item 36>

<item 37>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 37>

<item 38>
Asian Man Records
Asian Man Records is a DIY record label run by Mike Park in Monte Sereno, California. Park started a record label and began releasing music in 1989 under the
name Dill Records, with the Asian Man label established May 1996.
</item 38>

<item 39>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 39>

<item 40>
Just to See You Smile
``Just to See You Smile ''is a song written by Mark Nesler and Tony Martin, and performed by American country music artist Tim McGraw. It was released in August
1997 as the third single from McGraw's fourth studio album Everywhere. Having spent 42 weeks on the Billboard chart, it set what was then a record for being the
longest - running single on the Billboard country chart since the inception of Nielsen SoundScan in 1990. It was also the longest chart run for any country
single in the 1990s.
</item 40>

<item 41>
Burning Heart Records
Burning Heart Records is an independent record label formed in 1993 in Fagersta, Sweden and currently based in Örebro. It has a close affiliation with
Californian label Epitaph Records, who own the rights to distribute Burning Heart's output in North America. It also started a German office in Berlin in the
end of 2003.
</item 41>

<item 42>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 42>

<item 43>
What's in Our Heart
What's in Our Heart is an album by American country music artists George Jones and Melba Montgomery released in 1963 on United Artists Records.
</item 43>

<item 44>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 44>

<item 45>
Graeme Goodall
Graeme Goodall (1932 – 3 December 2014) was an Australian recording engineer and record label owner who was a key figure in the early days of Jamaica's
recording industry, constructing several of the Island's studios, co-founding Island Records, and operating other labels in the United Kingdom releasing
Jamaican music.
</item 45>

<item 46>
Get Right with the Man
Get Right with the Man is the fourth studio album released by American musical duo Van Zant. It was released in 2005 by Columbia Records. It peaked at number 2
on the Top Country Albums chart, and was certified Gold by the RIAA. The album includes the singles "Help Somebody", "Nobody Gonna Tell Me What to Do" and
"Things I Miss the Most".
</item 46>

<item 47>
Lovin' All Night
"Lovin' All Night" is a song written and performed by American country music artist Rodney Crowell. It was released in March 1992 as the first single from his
album "Life Is Messy". The song peaked at number 10 on the Billboard Hot Country Singles and Tracks chart.
</item 47>

<item 48>
Strange Little Girl
"Strange Little Girl" by the Stranglers was released in the UK in 1982 as their last single while signed to Liberty Records (part of EMI). By the time of
release, the band had already decided to leave the label for Epic Records, and this last single was part of the severance deal, along with the compilation
album, "The Collection 1977-1982".
</item 48>

<item 49>
I'm Still in Love with You (Al Green album)
I'm Still in Love with You is the fifth studio album by the American gospel and soul singer Al Green, released on October 23, 1972, on Hi Records. Recording
sessions took place during 1972. The album was produced solely by Willie Mitchell. The album peaked at number four on the US "Billboard" 200 and number one on
the US Top R&B/Hip-Hop Albums and produced four singles: "Love and Happiness" which was rated ninety-eight on "Rolling Stones"'s 500 Greatest Songs of All Time
as well as "I'm Still in Love with You" and "Look What You Done for Me" which were top five hits on the US Pop Chart. In 2003, the album was ranked number 285
on the 500 greatest albums of all time by "Rolling Stone".
</item 49>

<item 50>
Select Records
Select Records is an American record label. Among its most popular acts were the Real Roxanne, Chubb Rock, AMG, The Jerky Boys, Kid 'n Play, UTFO, Whistle, and
Gary Private. From 1990 to 1995, it had a distribution deal with Elektra Records and is still distributed by the Warner Music Group's Alternative Distribution
Alliance. It also had a dance-music sub-label called Active Records.
</item 50>

<item 51>
Is She Really Going Out with Him?
``Is She Really Going Out with Him? ''is the first single released by British musician Joe Jackson in September 1978. The track, which was to achieve greater
commercial success when reissued in 1979, was included on Jackson's debut album, Look Sharp!.
</item 51>

<item 52>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 52>

<item 53>
Here Comes the Hotstepper
``Here Comes the Hotstepper ''is a song co-written and recorded by Jamaican dancehall artist Ini Kamoze. It was released as the lead single from his 1994 album
Here Comes the Hotstepper.
</item 53>

<item 54>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 54>

<item 55>
Jason Deere
Jason Todd Deere (born December 19, 1968 in Enid, Oklahoma) is an American singer, songwriter and record producer. He has written memorable songs for acts like
Lady Antebellum, Little Big Town, LeAnn Rimes, Jessica Simpson, Jim Brickman, SHeDAISY, Be Be Winans, Natalie Grant, Point of Grace, Wanessa Camargo, Leonardo,
Luiza Possi, The Wreckers and he has a lengthy list of film, television and production credits.
</item 55>

<item 56>
Gameface
Gameface is the debut studio album by Filipino pop/R&B singer Jay R, released in the Philippines in August 2003 by Universal Records. He produced the album
together with Ray Brown and Troy Johnson, in partnership with NuLife and his record label. To date, the album has reached Platinum status by the Philippine
Association of the Record Industry (PARI), denoting over 30,000 units sold in the country.
</item 56>

<item 57>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 57>

<item 58>
More Protein
More Protein is a record label started by Boy George and Jeremy Healy in 1989. It was created after finding a label to release the Jeremy Healy produced E-Zee
Possee song Everything Starts With an 'E', which attained notoriety through its explicit discussion of drugs, proved impossible.
</item 58>

<item 59>
Love King
Love King is the third studio album by American recording artist and producer The-Dream, released June 29, 2010, on Radio Killa Records with distribution by Def
Jam Recordings. He produced the album with Christopher "Tricky" Stewart and Los Da Mystro. It expands on the suite-like production style and lyrical themes of
The-Dream's previous albums. His lyrics are characterized by arrogance and swagger, and deal with traditional R&B themes such as love, sex, money, and
infidelity. "Love King" has been noted by music writers for its layered musical elements and detailed production.
</item 59>

<item 60>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 60>

<item 61>
My Heart (Lorrie Morgan album)
My Heart is the eighth studio album released by country music artist Lorrie Morgan. It features two chart singles: "Here I Go Again" (#72) and "Maybe Not
Tonight", a duet with Sammy Kershaw (#17). The latter song was also included on Kershaw's 1999 album "Maybe Not Tonight". The track "The Only Thing That Looks
Good on Me Is You" is a cover of a Bryan Adams song.
</item 61>

<item 62>
Good Love (Sheek Louch song)
"Good Love" is a song by American rapper Sheek Louch, released as the first single from his third album "Silverback Gorilla" (2008). The song samples "Tonight
Is The Night" by Betty Wright and was produced by Red Spyda. The song is about him touring and meeting different women but all he is really looking for is "Good
Love". The song was ranked #30 on the www.about.com "Top 100 Rap Songs of 2008".
</item 62>

<item 63>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 63>

<item 64>
Hints Allegations and Things Left Unsaid
Hints Allegations and Things Left Unsaid is the debut studio album by the American rock band Collective Soul. It was originally released on an indie label in
Atlanta called Rising Storm Records in 1993. The track "Shine" gained the band attention thanks to college radio. They later signed on with Atlantic Records and
the album was released on CD in 1994 under the Atlantic label.
</item 64>

<item 65>
I'm Leaving It Up to You
``I'm Leaving It Up to You ''Single by Dale & Grace from the album I'm Leaving It Up to You B - side`` Stop and Think It Over'' Released September 1963 Format
45 rpm Recorded 1963 Genre Pop, doo - wop Length 2: 13 Label Montel Songwriter (s) Don F. Harris, Dewey Terry Producer (s) Sam Montel Dale & Grace singles
chronology ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964) ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964)
</item 65>

<item 66>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 66>

<item 67>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 67>

<item 68>
Sunset Man
Sunset Man is the second studio album from American country music singer James Otto, released April 8, 2008 on Warner Bros. Records. The lead-off single, "Just
Got Started Lovin' You", reached Number One on the "Billboard" Hot Country Songs charts in May 2008. Following it were "For You" and "These Are the Good Ole
Days", both of which peaked in the mid-30s. As of May 2010, the album has sold 389,000 according to Nielsen SoundScan.
</item 68>

<item 69>
La La La (Never Give It Up)
"La La La (Never Give It Up)" is the debut single by Swedish singer and songwriter September. It was released on 2 June 2003 on Stockholm Records and is
featured on September's self-titled debut album, released in 2004. "La La La (Never Give It Up)" peaked at #8 on the Swedish single chart. As of December 2007,
it is ranked as #653 on Best place of all time on the Swedish charts.
</item 69>

<item 70>
Sonic Youth Recordings
Sonic Youth Recordings (sometimes referred to as SYR) is a record label established by American alternative rock band Sonic Youth in 1996. SYR was set up to
allow the band to release records by themselves and their friends without the commercial pressures of a major label. As a result, the work on this label tends
towards free improvisation and experimental music.
</item 70>

<item 71>
Barbara Pittman
Barbara Pittman (April 6, 1938 – October 29, 2005) was an American singer, one of the few female singers to record at Sun Studio. As a young teenager, she
recorded some demos of songs for others. Pittman's most popular recordings include "I Need A Man" on the Sun label and "Two Young Fools In Love", released on
Sam Phillips' International label.
</item 71>

<item 72>
Love Has Come for You
Love Has Come for You is a 2013 bluegrass music CD featuring a 13 song collaboration of original songs by Steve Martin (music) and Edie Brickell (lyrics). The
album cover art is a painting entitled "After Dinner Drinks" (2008) by Martin Mull; the original work is in Steve Martin's personal art collection. Produced by
Peter Asher, the album features musical appearances by Esperanza Spalding, Sara Watkins, Waddy Wachtel and others. The record also features all five members of
Steep Canyon Rangers who would back Martin and Brickell for the duration of the tour following the record release.
</item 72>

<item 73>
Stevie Wonder
Wonder was put in the care of producer and songwriter Clarence Paul, and for a year they worked together on two albums. Tribute to Uncle Ray was recorded first,
when Wonder was still 11 years old. Mainly covers of Ray Charles's songs, it included a Wonder and Paul composition, ``Sunset ''. The Jazz Soul of Little Stevie
was recorded next, an instrumental album consisting mainly of Paul's compositions, two of which,`` Wondering'' and ``Session Number 112 '', were co-written with
Wonder. Feeling Wonder was now ready, a song,`` Mother Thank You'', was recorded for release as a single, but then pulled and replaced by the Berry Gordy song
``I Call It Pretty Music, But the Old People Call It the Blues ''as his début single; released summer 1962, it almost broke into the Billboard 100, spending one
week of August at 101 before dropping out of sight. Two follow - up singles,`` Little Water Boy'' and ``Contract on Love '', both had no success, and the two
albums, released in reverse order of recording -- The Jazz Soul of Little Stevie in September 1962 and Tribute to Uncle Ray in October 1962 -- also met with
little success.
</item 73>

<item 74>
I Belong to Me
"I Belong to Me" is a song by American recording artist Jessica Simpson from her fifth studio album, "A Public Affair". The song was written by Diane Warren and
produced by Stargate. It was released on September 26, 2006 by Epic Records, as the second single from the album. Originally the song was not included in the
standard version of the album, but was released in a version of Walmart as a bonus track. The lyrics of "I Belong to Me" is constructed in verse-chorus format
and focuses on the dissatisfaction of love.
</item 74>

<item 75>
For Someone I Love
For Someone I Love is an album by vibraphonist Milt Jackson featuring big band performances arranged by Melba Liston recorded in 1963 and released on the
Riverside label.
</item 75>

<item 76>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 76>

<item 77>
Desde El Principio
"Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had
been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to
the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con
Lola".
</item 77>

<item 78>
Beyoncé
Beyoncé's first solo recording was a feature on Jay Z's "'03 Bonnie & Clyde" that was released in October 2002, peaking at number four on the U.S. Billboard Hot
100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo efforts.
The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead single, "Crazy
in Love", featuring Jay Z, became Beyoncé's first number-one single as a solo artist in the US. The single "Baby Boy" also reached number one, and singles, "Me,
Myself and I" and "Naughty Girl", both reached the top-five.
</item 78>

<item 79>
Just the Two of Us (Grover Washington Jr. song)
``Just the Two of Us ''Single by Grover Washington Jr. & Bill Withers from the album Winelight B - side`` Make Me a Memory (Sad Samba)'' Released February 1981
Recorded 1980 Genre R&B jazz Length 7: 23 (album version) 3: 58 (7 ''edit) Label Elektra Records Songwriter (s) Bill Withers, Ralph MacDonald, William Salter
Producer (s) Grover Washington Jr., Ralph MacDonald Grover Washington Jr. singles chronology ``Winelight'' (1980)`` Just the Two of Us ''(1981) ``Be Mine
(Tonight)'' (1982)`` Winelight ''(1980) ``Just the Two of Us'' (1981)`` Be Mine (Tonight) ''(1982)
</item 79>

<item 80>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 80>

<item 81>
Bob Shad
Robert "Bob" Shad (born Abraham Shadrinsky; February 12, 1920 – March 13, 1985) was an American record producer and record label owner. He produced the first
album by Big Brother and the Holding Company (featuring Janis Joplin). Among his more successful labels were Time Records, Brent Records, and Mainstream
Records.
</item 81>

<item 82>
Unmistakably Lou
Unmistakably Lou is an album by American R&B singer Lou Rawls, released in 1977 on the Philadelphia International Records label. It was Rawls' second PIR album
and performed respectably (#14 R&B and #41 pop), although its sales fell well short of his 1976 PIR debut "All Things in Time". Only one single, "See You When I
Git There", was released from the album in the US; alongside "You'll Never Find Another Love Like Mine" and "Lady Love", it remains one of Rawls' best-known PIR
songs. Like its predecessor, "Unmistakably Lou" is a well-regarded album for its mix of high-quality Philadelphia soul songs and other more jazz-influenced
tracks (atypical and distinctive for a PIR production). Rawls won the Grammy Award for Best Male R&B Vocal Performance for the album in 1978.
</item 82>

<item 83>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 83>

<item 84>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 84>

<item 85>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 85>

<item 86>
Love Hurts
The song was introduced in December 1960 as an album track on A Date with The Everly Brothers, but was never released as a single (A-side or B - side) by the
Everlys. The first hit version of the song was by Roy Orbison, who earned Australian radio play, hitting the Top Five of that country's singles charts in 1961.
A recording by Emmylou Harris and Gram Parsons was included on Parsons' posthumously released Grievous Angel album. After Parsons' 1973 death, Harris made the
song a staple of her repertoire, and has included it in her concert set lists from the 1970s to the present. Harris has since re-recorded the song twice.
</item 86>

<item 87>
My Baby's Got Good Timing
"My Baby's Got Good Timing" is a song co-written and recorded by American country music artist Dan Seals. It was released in October 1984 as the second single
from his album "San Antone". It peaked at #2, thus becoming his first top 5 hit. The song was written by Seals and Bob McDill.
</item 87>

<item 88>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 88>

<item 89>
Sony Music
In 1929, ARC was founded through a merger of several smaller record companies, which, ultimately, transformed into one enterprise known as SME. In the depths of
the Great Depression, the Columbia Phonograph Company (founded in 1888) in the U.S. (including its Okeh Records subsidiary) was acquired by ARC in 1934.
</item 89>

<item 90>
Cool It Now
With the group now signed to MCA Records, "Cool It Now" (and the album from which it came) was given more extensive and widespread promotion than any single
from their previous album (which had been released through a smaller, independent label), and helped bring the group a bigger fan base. The song was the group's
first top 10 pop single, peaking at number four on the pop chart, and their second number one R&B hit.
</item 90>

<item 91>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 91>

<item 92>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 92>

<item 93>
Hamburg Records
Hamburg Records is a Hamburg, Germany based independent record label and artist management owned by Pyogenesis vocalist Flo V. Schwarz.
</item 93>

<item 94>
Just Got Started Lovin' You
"Just Got Started Lovin' You" is a song co-written and recorded by American country music artist James Otto. It was released in July 2007 as the first single
from his album "Sunset Man". On the Hot Country Songs chart dated for May 17, 2008, the song has also become Otto's first (and to date, his only) number-one
hit. The song was also the number one song on Billboard's year-end 2008 Hot Country Songs chart.
</item 94>

<item 95>
I'm Lovin' It (song)
``I'm Lovin 'It ''Single by Justin Timberlake from the album Live From London B - side`` Last Night'' Released November 20, 2003 (2003 - 11 - 20) Format Digital
download maxi single Recorded 2003 Length 3: 42 Label Jive Songwriter (s) Pusha T Pharrell Williams Stars Hollow Andreas Forberger Franco Tortora Producer (s)
The Neptunes Justin Timberlake singles chronology ``Señorita ''(2003)`` I'm Lovin' It'' (2003) ``Signs ''(2005)`` Señorita'' (2003) ``I'm Lovin 'It ''(2003)``
Signs'' (2005)
</item 95>

<item 96>
Statiras Records
Statiras Records is a sub-label of Progressive Records which Progressive founder Gus Statiras launched in the 1980s that recorded jazz musical artists for
release on LP and CD.
</item 96>

<item 97>
Love Sign
"Love Sign" is a song by American musician Prince, from the "1-800-NEW-FUNK" compilation album released by his independent record label NPG Records in 1994.
</item 97>

<item 98>
I'm Lovin' It (song)
``I'm Lovin 'It ''is a song recorded by American singer - songwriter Justin Timberlake. It was written by Pusha T and produced by The Neptunes.
</item 98>

<item 99>
That's All Right
Elvis Presley's version was recorded in July 1954. Its catalogue number was Sun 209. The label reads ``That's All Right ''(omitting`` Mama'' from the original
title), and names the performers as Elvis Presley, Scotty and Bill. Arthur Crudup was credited as the composer on the label of Presley's single, but even after
legal battles into the 1970s, was reportedly never paid royalties. An out - of - court settlement was supposed to pay Crudup an estimated $60,000 in back
royalties, but never materialized. Crudup had used lines in his song that had been present in earlier blues recordings, including Blind Lemon Jefferson's 1926
song ``That Black Snake Moan ''.
</item 99>

<item 100>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 100>
=== END ITEM id=94b813fa7efba27c ===

=== ITEM id=5aa31ab46e4f931e ===
Gold sentences and facts:
Sentence 0: The phrase baby boom refers to a noticeable increase in the birth rate. The post-war population increase was described as a ``boom ''by various newspaper reporters, including Sylvia F. Porter in a column for the May 4, 1951, edition of the New York Post, based on the increase in the population of the U.S. of 2,357,000 in 1950. According to the Oxford English Dictionary, the first recorded use of`` baby boomer'' is from 1970 in an article in The Washington Post. Various authors have delimited the baby boom period differently. Landon Jones, in his book Great Expectations: America and the Baby Boom Generation (1980), defined the span of the baby - boom generation as extending from 1943 through 1960, when annual births increased over 4,000,000. Authors William Strauss and Neil Howe, well known for their generational theory, define the social generation of Boomers as that cohort born from 1943 to 1960, who were too young to have any personal memory of World War II, but old enough to remember the postwar American High.
  Fact 0.0: The phrase baby boom refers to a noticeable increase in the birth rate.
  Fact 0.1: The post-war population increase was described as a boom by various newspaper reporters.
  Fact 0.2: Sylvia F. Porter described the post-war population increase as a boom in a column.
  Fact 0.3: Sylvia F. Porter's column was in the May 4, 1951, edition of the New York Post.
  Fact 0.4: The described boom was based on a U.S. population increase of 2,357,000 in 1950.
  Fact 0.5: According to the Oxford English Dictionary, the first recorded use of 'baby boomer' is from 1970.
  Fact 0.6: The first recorded use of 'baby boomer' appeared in an article in The Washington Post.
  Fact 0.7: Various authors have delimited the baby boom period differently.
  Fact 0.8: Landon Jones wrote the book Great Expectations: America and the Baby Boom Generation in 1980.
  Fact 0.9: Landon Jones defined the span of the baby-boom generation as extending from 1943 through 1960.
  Fact 0.10: Annual births increased over 4,000,000 during 1943 through 1960.
  Fact 0.11: William Strauss and Neil Howe are well known for their generational theory.
  Fact 0.12: William Strauss and Neil Howe define the social generation of Boomers as the cohort born from 1943 to 1960.
  Fact 0.13: Boomers were too young to have any personal memory of World War II.
  Fact 0.14: Boomers were old enough to remember the postwar American High.
Sentence 1: The Washington Post is an American daily newspaper founded on December 6, 1877. It is the largest newspaper published in Washington, D.C., the capital city of the United States, and has a particular emphasis on national politics. Its slogan is ``Democracy Dies in Darkness. ''Daily broadsheet editions are printed for the District of Columbia, Maryland, and Virginia.
  Fact 1.0: The Washington Post is an American daily newspaper.
  Fact 1.1: The Washington Post was founded on December 6, 1877.
  Fact 1.2: The Washington Post is the largest newspaper published in Washington, D.C.
  Fact 1.3: Washington, D.C. is the capital city of the United States.
  Fact 1.4: The Washington Post has a particular emphasis on national politics.
  Fact 1.5: The Washington Post's slogan is "Democracy Dies in Darkness."
  Fact 1.6: The Washington Post prints daily broadsheet editions for the District of Columbia.
  Fact 1.7: The Washington Post prints daily broadsheet editions for Maryland.
  Fact 1.8: The Washington Post prints daily broadsheet editions for Virginia.

Retrieved items:
<item 1>
Alfred E. Neuman
Alfred E. Neuman is the fictitious mascot and cover boy of the American humor magazine Mad. The character's face had drifted through U.S. iconography for
decades before being claimed by Mad editor Harvey Kurtzman in 1954 and later named by the magazine's second editor Al Feldstein in 1956. Since his debut in Mad,
Neuman's likeness has appeared on the cover of all but a handful of the magazine's 550 + issues, distinguished by jug ears, a missing front tooth, and one eye
lower than the other. His face is rarely seen in profile; he has virtually always been shown in front view, directly from behind, or in silhouette.
</item 1>

<item 2>
The Sun (United Kingdom)
Murdoch has responded to some of the arguments against the newspaper by saying that critics are "snobs" who want to "impose their tastes on everyone else",
while MacKenzie claims the same critics are people who, if they ever had a "popular idea", would have to "go and lie down in a dark room for half an hour". Both
have pointed to the huge commercial success of the Sun in this period and its establishment as Britain's top-selling newspaper, claiming that they are "giving
the public what they want". This conclusion is disputed by critics. John Pilger has said that a late-1970s edition of the Daily Mirror, which replaced the usual
celebrity and domestic political news items with an entire issue devoted to his own front-line reporting of the genocide in Pol Pot's Cambodia, not only outsold
The Sun on the day it was issued but became the only edition of the Daily Mirror to ever sell every single copy issued throughout the country, something never
achieved by The Sun.
</item 2>

<item 3>
Richmond, Virginia
The Richmond Times-Dispatch, the local daily newspaper in Richmond with a Sunday circulation of 120,000, is owned by BH Media, a subsidiary of Warren Buffett's
Berkshire Hathaway company. Style Weekly is a standard weekly publication covering popular culture, arts, and entertainment, owned by Landmark Communications.
RVA Magazine is the city's only independent art music and culture publication, was once monthly, but is now issued quarterly. The Richmond Free Press and the
Voice cover the news from an African-American perspective.
</item 3>

<item 4>
The Globe and Mail
The Globe and Mail is a Canadian newspaper printed in five cities in western and central Canada. With a weekly readership of 2,018,923 in 2015, it is Canada's
most widely read newspaper on weekdays and Saturdays, although it falls slightly behind the Toronto Star in overall weekly circulation because the Star
publishes a Sunday edition while the Globe does not. The Globe and Mail is regarded by some as Canada's ``newspaper of record ''. The newspaper is owned by The
Woodbridge Company, based in Toronto.
</item 4>

<item 5>
Haarlems Dagblad
The Haarlems Dagblad is a regional newspaper in Haarlem, Netherlands. It makes claim to being the newspaper with the oldest publishing history in the world,
even if this claim is based on its (forced) merger with another title.
</item 5>

<item 6>
Sunday Mercury (New York)
The Sunday Mercury (1839–1896) (sometimes referred to as the New York Sunday Mercury) was a weekly Sunday newspaper published in New York City that grew to
become the highest-circulation weekly newspaper (at least by its own claims) in the United States at its peak. It was known for publishing and popularizing the
work of many notable 19th-century writers, including Charles Farrar Browne and Robert Henry Newell, and was the first Eastern paper to publish Mark Twain. It
was also the first newspaper to provide regular coverage of baseball, and was popular for the extensive war correspondence from soldiers it published during the
Civil War.
</item 6>

<item 7>
Linwood Boomer
Linwood Boomer (born October 9, 1955) is a Canadian - American television producer, writer, and former actor. He is well known for playing the role of Adam
Kendall on the drama Little House on the Prairie, and for creating the Fox sitcom Malcolm in the Middle.
</item 7>

<item 8>
Kyunghyang Shinmun
The Kyunghyang Shinmun or Kyonghyang Sinmun is a major daily newspaper published in South Korea. It is based in Seoul. The name literally means "Urbi et Orbi
Daily News".
</item 8>

<item 9>
Roy MacSkimming
Born in Ottawa, Ontario and educated at the University of Toronto, MacSkimming broke into book publishing in 1964 at Clarke, Irwin and later co-founded New
Press, one of Canada's leading small presses of the 1970s. He has been books editor and literary columnist at "The Toronto Star", and has contributed to a
number of newspapers and periodicals, including "The Globe and Mail", "The Ottawa Citizen", "Maclean's" and "Saturday Night". MacSkimming has served as
publishing officer with the Canada Council for the Arts, and policy director of the Association of Canadian Publishers.
</item 9>

<item 10>
Born in the U.S.A. (song)
``Born in the U.S.A. ''is a 1984 song written and performed by Bruce Springsteen, and released on the album of the same name. One of Springsteen's best - known
singles, Rolling Stone ranked the song 275th on their list of`` The 500 Greatest Songs of All Time'', and in 2001, the RIAA's Songs of the Century placed the
song 59th (out of 365). The song addresses the harmful effects of the Vietnam War on Americans and the treatment of Vietnam veterans upon their return home. It
is an ironic retort to the indifference and hostility with which Vietnam veterans were met.
</item 10>

<item 11>
Baby boomers
The phrase baby boom refers to a noticeable increase in the birth rate. The post-war population increase was described as a ``boom ''by various newspaper
reporters, including Sylvia F. Porter in a column for the May 4, 1951, edition of the New York Post, based on the increase in the population of the U.S. of
2,357,000 in 1950. According to the Oxford English Dictionary, the first recorded use of`` baby boomer'' is from 1970 in an article in The Washington Post.
Various authors have delimited the baby boom period differently. Landon Jones, in his book Great Expectations: America and the Baby Boom Generation (1980),
defined the span of the baby - boom generation as extending from 1943 through 1960, when annual births increased over 4,000,000. Authors William Strauss and
Neil Howe, well known for their generational theory, define the social generation of Boomers as that cohort born from 1943 to 1960, who were too young to have
any personal memory of World War II, but old enough to remember the postwar American High.
</item 11>

<item 12>
Hicky's Bengal Gazette
Hicky's Bengal Gazette or the Original Calcutta General Advertiser was an English language weekly newspaper published in Kolkata (then Calcutta), the capital of
British India. It was the first newspaper printed in Asia, and was published for two years, before the East India Company seized the newspaper's types and
printing press. Founded by James Augustus Hicky, a highly eccentric Irishman who had previously spent two years in jail for debt, the newspaper was a strong
critic of the administration of the Governor General Warren Hastings. The newspaper was important for its provocative journalism well before its time and its
fight for free expression in India.
</item 12>

<item 13>
Vancouver Courier
The Vancouver Courier is a Canadian semiweekly local newspaper published in Vancouver, British Columbia, by the Van-Net chain owned by Glacier Media Group.
Currently, it is Canada's largest distributed community newspaper, with a weekly distribution of 265,000. The circulation estimate includes The "Vancouver
Courier", The "Vancouver Courier Downtown", and the "Vancouver Courier Westside", and The "Vancouver Courier Eastside" on Wednesdays.
</item 13>

<item 14>
Lieutenant Boomer
Lieutenant Boomer, later known as Colonel Boomer, was a character on the 1978-1979 television series "Battlestar Galactica" and its spin-off series "Galactica
1980". He was portrayed on both series by Herbert Jefferson Jr. Boomer was a lieutenant in the Colonial Service, an officer with a background in engineering and
communications. He was also an ace Colonial Viper pilot, and had pulled a tour of duty in the frozen environment of Ice Station Thule; this made Boomer useful
for similar missions in the series, such as in the episode "Gun on Ice Planet Zero".
</item 14>

<item 15>
Daily Reporter (Greenfield, Indiana)
The Daily Reporter is an American daily newspaper published Mondays through Saturdays in Greenfield, Indiana. It is owned by Home News Enterprises.
</item 15>

<item 16>
De Krant
Maandblad de Krant (formerly de Hollandse Krant) is a monthly magazine for Dutch immigrants in Canada and the United States. Since April 2008 it has been
published by Mokeham Publishing Inc. First in Penticton, British Columbia, in 2013 the publishing firm relocated to Oakville, Ontario. Previously it was
published by the Timmer Publishing Company in Langley. Maandblad de Krant is also known to its readers as De Krant, which is Dutch for "the Newspaper". It is
printed in a tabloid newspaper format and is the only North American publication that caters to Dutch immigrants. De Krant has a monthly column in West Frisian,
covering a quarter page. It is the only publication in North America that publishes original material in the West Frisian language.
</item 16>

<item 17>
Linwood Boomer
Linwood Boomer (born October 9, 1955) is a Canadian - American television producer, writer, and former actor. He is known for playing the role of Adam Kendall
on the drama Little House on the Prairie, and for creating the Fox sitcom Malcolm in the Middle.
</item 17>

<item 18>
Inland Valley Daily Bulletin
Donrey Media formed the paper in 1990 by merging the "Progress Bulletin" of Pomona with "The Daily Report" of Ontario. Donrey had owned both papers since 1967.
It is now owned by Digital First Media, who took control of the paper from Donrey in 1999.
</item 18>

<item 19>
Ann Arbor, Michigan
The Ann Arbor News, owned by the Michigan-based Booth Newspapers chain, is the major daily newspaper serving Ann Arbor and the rest of Washtenaw County. The
newspaper ended its 174-year print run in 2009, due to economic difficulties. It was replaced by AnnArbor.com, but returned to a limited print publication under
its former name in 2013. Another Ann Arbor-based publication that has ceased production was the Ann Arbor Paper, a free monthly. Ann Arbor has been said to be
the first significant city to lose its only daily paper. The Ann Arbor Chronicle, an online newspaper, covered local news, including meetings of the library
board, county commission, and DDA until September 3, 2014.
</item 19>

<item 20>
The Washington Post
The Washington Post is an American daily newspaper founded on December 6, 1877. It is the largest newspaper published in Washington, D.C., the capital city of
the United States, and has a particular emphasis on national politics. Its slogan is ``Democracy Dies in Darkness. ''Daily broadsheet editions are printed for
the District of Columbia, Maryland, and Virginia.
</item 20>
=== END ITEM id=5aa31ab46e4f931e ===
