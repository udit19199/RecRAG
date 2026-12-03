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

=== ITEM id=6c1801a66c6a8638 ===
Gold sentences and facts:
Sentence 0: Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m. Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
  Fact 0.0: Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt.
  Fact 0.1: Permission to Fly was released on July 22, 2008 to all Limited Too stores only.
  Fact 0.2: Permission to Fly was released on iTunes in September 2008.
  Fact 0.3: Permission to Fly was given a physical release on August 26, 2008.
  Fact 0.4: The worldwide premiere of Permission to Fly was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time.
  Fact 0.5: The encore of Permission to Fly aired on July 21, 2008 at 10:00 a.m. Pacific Time and 1:00 p.m. Eastern Time.
  Fact 0.6: For unknown reasons, Permission to Fly was removed from the iTunes Store on September 19, 2008.
Sentence 1: No Ordinary Girl is the debut album by Jordan Pruitt, released in the United States on February 6, 2007 by Hollywood Records. The album debuted and peaked at number sixty-four on the "Billboard" 200 with 14,000 copies sold in its first week and to date has sold 187,887 in the United States. This album had moderate success because of the songs included in the Disney Channel movies "Read It and Weep" and "Jump In". Pruitt supported the album with "The Cheetah Girls The Party's Just Begun Tour" and "".
  Fact 1.0: No Ordinary Girl is the debut album by Jordan Pruitt.
  Fact 1.1: No Ordinary Girl was released in the United States on February 6, 2007 by Hollywood Records.
  Fact 1.2: No Ordinary Girl debuted and peaked at number sixty-four on the Billboard 200.
  Fact 1.3: No Ordinary Girl sold 14,000 copies in its first week.
  Fact 1.4: No Ordinary Girl has sold 187,887 copies in the United States to date.
  Fact 1.5: No Ordinary Girl had moderate success because of songs included in the Disney Channel movies 'Read It and Weep' and 'Jump In'.
  Fact 1.6: Jordan Pruitt supported No Ordinary Girl with 'The Cheetah Girls The Party's Just Begun Tour'.

Retrieved items:
<item 1>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 1>

<item 2>
Hawk Nelson
Dunn's departure from the band, with Steingard replacing him on vocals marked the shift in the band's genre from fast-paced pop punk to a softer, contemporary
alternative pop rock. On December 11, 2012, Hawk Nelson announced they had signed with Fair Trade Services. "Made" was released on April 2, 2013. The album's
release was preceded by the release of the album's debut single on January 15, 2013, "Words", featuring Bart Millard of MercyMe, which reached No. 1 on the
Christian Hot AC/CHR charts.
</item 2>

<item 3>
Big Blue Note
"Big Blue Note" is a song co-written and recorded by American country music artist Toby Keith. It was released in September 2005 as the third and final single
from Keith's album "Honkytonk University". It peaked at number 5 on the United States country charts. Partway through the single's release, DreamWorks Records
closed its country division, so Keith promoted the album via his own label, Show Dog Nashville. Keith wrote the song with Scotty Emerick.
</item 3>

<item 4>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 4>

<item 5>
Roberta Flack
On her own, Flack scored her second # 1 hit in 1973, ``Killing Me Softly with His Song ''written by Charles Fox and Norman Gimbel, and originally performed by
Lori Lieberman. It was awarded both Record of the Year and Best Pop Vocal Performance, Female at the 1974 Grammy Awards. Its parent album was Flack's biggest -
selling disc, eventually earning double platinum certification. In 1974, Flack released`` Feel Like Makin 'Love,'' which became her third and final # 1 hit to
date on the Hot 100. That same year, Flack sang the lead on a Sherman Brothers song called ``Freedom '', which featured prominently at the opening and closing
of the movie Huckleberry Finn.
</item 5>

<item 6>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 6>

<item 7>
Getting Away with Murder (song)
"Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder". The song shows the band's new sound, the
sound of the song is hard rock instead of their previous nu metal sound. The song also features no rapping at all, something that was used in Papa Roach's
previous singles. The video is performance-based, showing the band playing in a Stock Exchange Hall with references filled with fans (including sexual imagery
which led the band's lead singer Jacoby Shaddix to describe the video as "stocks and bondage" in an MTV2 interview). It was directed by Motion Theory. The song
is also the former theme song for "WWE Tough Enough". It was featured in the 2004 video game "" It was also featured in the video game "MX vs. ATV Unleashed" in
2005.
</item 7>

<item 8>
Emotional Rain
Emotional Rain is the seventh studio album by singer Lee Aaron, released on August 3, 1994 through A&M Records (Canada) and in 1995 through Koch Entertainment
(Europe); it was later reissued in 2004 through Solid Gold Records.
</item 8>

<item 9>
Don't Stop Believin'
``Do n't Stop Believin '''was recorded by the cast of American television series, Glee. It is the first single released from the soundtrack of the series, Glee:
The Music, Volume 1 and was performed on the first episode of the initial season,`` Pilot''. A portion of the song was performed again in the episode ``The
Rhodes Not Taken ''. A second version was performed by the cast in the first season's finale episode,`` Journey to Regionals'', for the glee club's Regionals
competition; it is included in the EP soundtrack, Glee: The Music, Journey to Regionals. A third version was performed by Lea Michele as Rachel Berry in the
nineteenth episode of the fourth season of the show, ``Sweet Dreams ''; it was released as a single April 23, 2013. A fourth version was performed in the 2014
episode`` New Directions''. The Glee arrangement was adapted from Petra Haden's version. The ``Regionals Version ''earned a nomination for Grammy Award for Best
Pop Performance by a Duo or Group with Vocals for the 2011 ceremony.
</item 9>

<item 10>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 10>

<item 11>
Crazy Love (Hawk Nelson album)
Crazy Love is the fifth studio album from Canadian Christian rock band Hawk Nelson. It was released on February 8, 2011. It is the last album with lead vocalist
Jason Dunn, who left the band in 2012 to pursue a solo career. The album netted a nomination for Best Contemporary Christian/Gospel Album at the Juno Awards of
2012.
</item 11>

<item 12>
Kingpin (Tinsley Ellis album)
Kingpin is a 2000 blues album by Tinsley Ellis. It was recorded at Ocean Way by David Z (also the producer) who also mixed at Javelina Recording Studio (both in
Nashville, Tennessee) for Supersonic Productions. It was mastered by George Marino at Sterling Sound New York. Tinsley wrote/co-wrote three of the songs.
</item 12>

<item 13>
I Can Only Imagine (MercyMe song)
``I Can Only Imagine ''was released in 2001 as the album's lead single. It gained significant airplay on Christian radio formats before crossing over to
mainstream radio formats such as adult contemporary and Top 40 in late 2003 and into 2004; to aid in promotion to these markets, a double A-side physical single
(combined with`` Word of God Speak'') was released in 2003. It charted on several formats, including the Billboard Adult Contemporary (where it peaked at No. 5)
and the Hot 100 (where it peaked at No. 71). In 2002, ``I Can Only Imagine ''earned the Dove Awards for 'Pop / Contemporary Recorded Song of the Year' and 'Song
of the Year'; Millard earned the Dove Award 'Songwriter of the Year' at the same ceremony. With 2.5 million copies sold, it is the best - selling Christian
single of all time, having been certified 2x platinum by the RIAA. As of 2018, it is the only Christian song to reach that milestone.
</item 13>

<item 14>
Followin' a Feelin'
Followin' a Feelin' is the third studio album by Australian country music artist Sherrié Austin. It was released in 2001 by WE Records and peaked at No. 43 on
the "Billboard" Top Country Albums chart. The album's only charted single was a cover of Dolly Parton's "Jolene". Austin's version of the song reached No. 55 on
the Hot Country Songs charts in July 2001.
</item 14>

<item 15>
Larry Norman
Larry David Norman (April 8, 1947 – February 24, 2008) was an American musician, singer, songwriter, record label owner, and record producer. He is considered
to be one of the pioneers of Christian rock music, and released more than 100 albums.
</item 15>

<item 16>
Ellahy Amen Records
Ellahy Amen Records is an American-French independent avant-garde record label, launched in 2002 by former Pigface member and experimental/avant-garde musician
Leila Bela. The record label is based both in Paris, France and Austin, Texas, United States. Currently, the label has three artists signed to the roster.
</item 16>

<item 17>
Up Where We Belong
``Up Where We Belong ''is a song written by Jack Nitzsche, Buffy Sainte - Marie and Will Jennings that was recorded by Joe Cocker and Jennifer Warnes for the
1982 film An Officer and a Gentleman. It reached record stores in July of that year to coincide with the release of the film. The song is about the belief that
love can withstand the struggles of a relationship and make it stronger.
</item 17>

<item 18>
This Ain't No Rag, It's a Flag
"This Ain't No Rag, It's a Flag", is a song written and performed by the Charlie Daniels Band and released as a bonus track on their 2001 album "Live!". It was
released in November 2001 as the first and only single from the live album. This song was written in response to the September 11 attacks. Its peak position was
number 33 on the US Country charts. The song is his highest-charted single since 1989's "Simple Man".
</item 18>

<item 19>
Back of My Mind
Back of My Mind is the fourth studio album by singer Christopher Cross, released in 1988 through Warner Bros. Records. After both the album and its singles
failed to chart in the United States (although "I Will (Take You Forever)" did chart in several other countries) and due in large part to the general decline in
sales beginning with "Another Page" (1983), Cross was soon released from Warner Bros. "Swept Away" was previously heard on a few episodes of the TV show
"Growing Pains" in 1987. It would be nearly five years until Cross signed a new recording contract with BMG and release a new album, "Rendezvous", in 1993.
</item 19>

<item 20>
Dragonfly (Masami Okui album)
Dragonfly is the tenth album by Masami Okui, released on 2 February 2005. This album is the first album she released under her own record label company
"Evolution".
</item 20>

<item 21>
Voices of Wonder
Voices of Wonder aka Voice of Wonder Records was one of the most important rock record labels in Oslo, Norway in the early 1990s. The label was fronted by a
small and intimate record store on Olaf Ryes plass, which in addition to the labels own artists specialized in the English Earache Records and the American Sub
Pop labels.
</item 21>

<item 22>
The Trouble with the Truth (song)
"The Trouble with the Truth" is a song written by Gary Nicholson, and recorded by American country music artist Patty Loveless. It was released in April 1997 as
the fifth and final single and title track from her album "The Trouble with the Truth".
</item 22>

<item 23>
Write This Down (band)
Write This Down is an American Christian rock band from Minneapolis, Minnesota. Formed in 2005, the band consists of vocalists and guitarists Nate Rockwell and
Mike Kuwica, bassist Nick Lombardo and drummer Chad Nichols. Their music has been featured on Internet-based radio stations, receiving regular rotation on
RadioU and ChristianRock.Net. On May 10, 2010, their album, "Write This Down", peaked at No. 45 on "Billboard's" Christian Albums chart.
</item 23>

<item 24>
Post-punk
During the initial punk era, a variety of entrepreneurs interested in local punk-influenced music scenes began founding independent record labels, including
Rough Trade (founded by record shop owner Geoff Travis) and Factory (founded by Manchester-based television personality Tony Wilson). By 1977, groups began
pointedly pursuing methods of releasing music independently , an idea disseminated in particular by the Buzzcocks' release of their Spiral Scratch EP on their
own label as well as the self-released 1977 singles of Desperate Bicycles. These DIY imperatives would help form the production and distribution infrastructure
of post-punk and the indie music scene that later blossomed in the mid-1980s.
</item 24>

<item 25>
Honey in the Lion's Head
Honey in the Lion's Head is an album by folk singer/guitarist Greg Brown. It is his second release on the Trailer Records label.
</item 25>

<item 26>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 26>

<item 27>
I'm Leaving It Up to You
``I'm Leaving It Up to You ''Single by Dale & Grace from the album I'm Leaving It Up to You B - side`` Stop and Think It Over'' Released September 1963 Format
45 rpm Recorded 1963 Genre Pop, doo - wop Length 2: 13 Label Montel Songwriter (s) Don F. Harris, Dewey Terry Producer (s) Sam Montel Dale & Grace singles
chronology ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964) ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964)
</item 27>

<item 28>
Carried Away (band)
Carried Away was a Canadian contemporary Christian musical group from Ontario, Canada. Signed to independent record label Glide Records until 2009, the group
released three studio albums.
</item 28>

<item 29>
Stevie Wonder
Wonder was put in the care of producer and songwriter Clarence Paul, and for a year they worked together on two albums. Tribute to Uncle Ray was recorded first,
when Wonder was still 11 years old. Mainly covers of Ray Charles's songs, it included a Wonder and Paul composition, ``Sunset ''. The Jazz Soul of Little Stevie
was recorded next, an instrumental album consisting mainly of Paul's compositions, two of which,`` Wondering'' and ``Session Number 112 '', were co-written with
Wonder. Feeling Wonder was now ready, a song,`` Mother Thank You'', was recorded for release as a single, but then pulled and replaced by the Berry Gordy song
``I Call It Pretty Music, But the Old People Call It the Blues ''as his début single; released summer 1962, it almost broke into the Billboard 100, spending one
week of August at 101 before dropping out of sight. Two follow - up singles,`` Little Water Boy'' and ``Contract on Love '', both had no success, and the two
albums, released in reverse order of recording -- The Jazz Soul of Little Stevie in September 1962 and Tribute to Uncle Ray in October 1962 -- also met with
little success.
</item 29>

<item 30>
Just Be Free
Just Be Free is a demo album released by Warlock Records featuring music recorded by American singer Christina Aguilera. After finishing her run on "The New
Mickey Mouse Club", a then fifteen-year-old Aguilera began recording the album with New Jersey-based producers Roberts Alleca and Michael Brown. The pair gave
Aguilera the opportunity to use a recording studio and presented her with demo music with the understanding that they could use the material for their own
purpose, but also claiming they would not commercially release the recordings. Musically, the album consisted of dance style tracks as well as ballads, and saw
Aguilera performing in Spanish language songs. The record was conceived to showcase Aguilera's vocals in an effort to reach out to record labels, a venture
which actually backfired after the recordings were not very well received among critics. Six years after the completion of the album and Aguilera had achieved
mainstream success, Brown and Allecca released the record and "Just Be Free" has sold over 128,000 copies in the United States.
</item 30>

<item 31>
Ticks (song)
``Ticks ''is a song co-written and recorded by American country music artist Brad Paisley. It was released in March 2007 as the first single from the album 5th
Gear. It reached the top of the Billboard Hot Country Songs Chart and was featured as a downloadable track for the video game Guitar Hero: World Tour. Paisley
wrote this song with Kelley Lovelace and Tim Owens.
</item 31>

<item 32>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 32>

<item 33>
How Am I Supposed to Live Without You
``How Am I Supposed to Live Without You ''was supposed to be recorded by the duo Air Supply. But when Arista President Clive Davis asked for permission to
change the lyrics of the chorus, Bolton refused, and Davis let go of the song. Subsequently Laura Branigan recorded it as written, and it became the first major
hit for the two songwriters. Bolton's own rendition became a worldwide hit in early 1990.
</item 33>

<item 34>
Airplay (band)
Airplay was a short-lived American band, formed by David Foster and Jay Graydon. The band released a self-titled album in 1980, containing "Nothin' You Can Do
About It" (originally recorded by The Manhattan Transfer) and a cover of the Earth, Wind & Fire hit "After the Love Has Gone", written by Foster and Graydon
with Bill Champlin.
</item 34>

<item 35>
Cargo Records (UK)
Cargo Records is a record label based in London, England, which distributes musical recordings in the United Kingdom and Europe. The company currently
distributes records in a wide variety of genres, both as a label in its own right and as a distributor for other independent record labels.
</item 35>

<item 36>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 36>

<item 37>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 37>

<item 38>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 38>

<item 39>
Freedom (Paul McCartney song)
"Freedom" is a song written and recorded by Paul McCartney in response to the September 11 attacks in 2001. McCartney was in New York City at the time of the
attacks and witnessed the event while sitting in a plane parked on the tarmac at New York's John F. Kennedy Airport.
</item 39>

<item 40>
I Won't Let You Down (OK Go song)
``I Wo n't Let You Down ''is a single by American rock band OK Go that was released as a single in December 8, 2014 and is part of their album Hungry Ghosts.
The video for the song was released on October 27, 2014. Like many of the band's past videos, the video is a one shot take recorded in double time showing the
band members and several hundred dancers on personal transportation devices performing intricate choreographed routines while filmed by a camera on a multirotor
aerial drone.
</item 40>

<item 41>
Night Rocker
Night Rocker is the debut studio album by the American actor David Hasselhoff. It was released in January 1985 on Silver Blue Records, produced by record
producer Joel Diamond.
</item 41>

<item 42>
Rebelle Records
Rebelle Records AB is a record label founded by Björn Afzelius in 1988. The name is a convergence of his two daughters' names "Rebecca" and "Isabelle". The
company, which holds the rights to all of Afzelius music is now located in Snekkersten, Denmark.
</item 42>

<item 43>
Gift of Screws
Gift of Screws is the fifth solo album by American musician and Fleetwood Mac vocalist/guitarist Lindsey Buckingham, and was released on September 15, 2008.
"Gift of Screws" peaked at #48 on the Billboard 200 album chart in September 2008. Additionally, it also reached number #15 on the Billboard Rock Album Chart.
</item 43>

<item 44>
Gameface
Gameface is the debut studio album by Filipino pop/R&B singer Jay R, released in the Philippines in August 2003 by Universal Records. He produced the album
together with Ray Brown and Troy Johnson, in partnership with NuLife and his record label. To date, the album has reached Platinum status by the Philippine
Association of the Record Industry (PARI), denoting over 30,000 units sold in the country.
</item 44>

<item 45>
Family (LeAnn Rimes album)
Family is the ninth studio album by American country recording artist LeAnn Rimes, released October 9, 2007, by Curb Records in the United States. It was
produced primarily by musician and record producer Dann Huff, with additional production by Tony Brown and guest vocalist Reba McEntire.
</item 45>

<item 46>
Hellos and Goodbyes
Hellos & Goodbyes by Buck-O-Nine was released in 2000 on Offramp Records, and consists of fifteen tracks recorded at a live performance in Japan in 1999, plus
five previously unreleased studio tracks. This album features drummer Jeff Hawthorne, who became the band's permanent drummer in 1998, and bassist John Bell,
who joined the band just a few weeks prior to their tour of Japan. In fact, Bell's first live performances with the band were on this tour. The studio tracks
were recorded later in 1999, at the same studio where "Libido" was recorded. Offramp Records was a label started by singer Jon Pebsworth and his wife Laura. The
label also released an album by The Scrimmage Heroes, band Buck-O-Nine toured with on its last U.S. tour. The tour ended prematurely when John Bell became ill
and required emergency surgery.
</item 46>

<item 47>
American Idol
19 Recordings, a recording label owned by 19 Entertainment, currently hold the rights to phonographic material recorded by all the contestants. 19 originally
partnered with Bertelsmann Music Group (BMG) to promote and distribute the recordings through its labels RCA Records, Arista Records, J Records, Jive Records.
In 2005-2007, BMG partnered with Sony Music Entertainment to form a joint venture known as Sony BMG Music Entertainment. From 2008-2010, Sony Music handled the
distribution following their acquisition of BMG. Sony Music was partnered with American Idol and distribute its music, and In 2010, Sony was replaced by as the
music label for American Idol by UMG's Interscope-Geffen-A&M Records.
</item 47>

<item 48>
A Perfect Sky
"A Perfect Sky" is Bonnie Pink's twenty-fifth single and first from the album "Thinking Out Loud". The single was released under the Warner Music Japan label on
June 28, 2006.
</item 48>

<item 49>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 49>

<item 50>
Let There Be Love (1953 Joni James album)
Let There Be Love is Joni James debut album, recorded in 1953 and released by MGM Records at the end of the year. It was released in a four-disc 10-inch 78-rpm
record box, in both a two-disc 7-inch 45-rpm extended-play foldout album and a four-disc 45-rpm regular-play box and on a 10-inch 33⅓-rpm album. The serial
number, 222, coincidentally included James's lucky number, "22," which appeared in many of her record serial numbers all over the world.br
</item 50>

<item 51>
I Can Only Imagine (MercyMe song)
``I Can Only Imagine ''was released in 2001 as the album's lead single. It gained significant airplay on Christian radio formats before crossing over to
mainstream radio formats such as adult contemporary and Top 40 in late 2003 and into 2004; to aid in promotion to these markets, a double A-side physical single
(combined with`` Word of God Speak'') was released in 2003. It charted on several formats, including the Billboard Adult Contemporary (where it peaked at No. 5)
and the Hot 100 (where it peaked at No. 71). In 2002, ``I Can Only Imagine ''earned the Dove Awards for 'Pop / Contemporary Recorded Song of the Year' and 'Song
of the Year'; Millard earned the Dove Award 'Songwriter of the Year' at the same ceremony. With 2.5 million copies sold, it is the best - selling Christian
single of all time, having been certified 3x platinum by the RIAA. As of 2018, it is the only Christian song to reach that milestone.
</item 51>

<item 52>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 52>

<item 53>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 53>

<item 54>
I Feel Lucky
"I Feel Lucky" is a song co-written and recorded by American country artist Mary Chapin Carpenter. It was released in May 1992 as the first single from the
album "Come On Come On". The song reached number 4 on the "Billboard" Hot Country Singles & Tracks chart. The Chipettes recorded a cover of this song for the
1992 album "Chipmunks in Low Places". It was written by Carpenter and Don Schlitz.
</item 54>

<item 55>
Hamburg Records
Hamburg Records is a Hamburg, Germany based independent record label and artist management owned by Pyogenesis vocalist Flo V. Schwarz.
</item 55>

<item 56>
Take Me Home, Country Roads
vinyl singles Audio sample file help
</item 56>

<item 57>
Spirit If...
Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew. It was released on September 18, 2007. The album is the first in a series
entitled "Broken Social Scene Presents:", with each album in the series being a particular member's solo efforts, assisted by fellow Broken Social Scene
members. Brendan Canning's album "Something for All of Us", the second in the series, was released in 2008.
</item 57>

<item 58>
Everything That Glitters (Is Not Gold)
"Everything That Glitters (Is Not Gold)" is a song co-written and recorded by American country music artist Dan Seals. It was released in March 1986 as the
third single from the album "Won't Be Blue Anymore". It peaked at number-one in both the United States and Canada. The song was written by Seals and Bob McDill.
</item 58>

<item 59>
Here I Am (Patty Loveless song)
"Here I Am" is a song written by Tony Arata, and recorded by American country music artist Patty Loveless. It was released in November 1994 as the second single
from her album "When Fallen Angels Fly". The song reached a number 4 peak in February 1995.
</item 59>

<item 60>
That Ain't No Way to Go
``That Ai n't No Way To Go ''Single by Brooks & Dunn from the album Hard Workin 'Man B - side`` I Ca n't Put Out This Fire'' Released March 28, 1994 Format CD
Single, 7 ''Recorded 1992 -- 1993 Genre Country Length 3: 37 Label Arista 12669 Songwriter (s) Kix Brooks Don Cook Ronnie Dunn Producer (s) Don Cook Scott
Hendricks Brooks & Dunn singles chronology ``Rock My World (Little Country Girl)'' (1993)`` That Ai n't No Way To Go ''(1994) ``She's Not the Cheatin' Kind''
(1994)`` Rock My World (Little Country Girl) ''(1993) ``That Ai n't No Way To Go'' (1994)`` She's Not the Cheatin 'Kind ''(1994)
</item 60>

<item 61>
The Suite Life on Deck
The show's theme song, ``Livin 'the Suite Life, ''was written by John Adair and Steve Hampton (who also wrote the themes for fellow Disney Channel series The
Suite Life of Zack & Cody, Phil of the Future, and Wizards of Waverly Place, as well as the theme for the ABC Kids series Power Rangers: RPM), with music
composed by Gary Scott (who also composed the music cues to signal scene changes and promo breaks, some of which are styled similarly to the theme), and is
performed by British singer Steve Rushton (who is only credited for performing the theme in the second season).
</item 61>

<item 62>
Permission to Fly
Permission to Fly is the second and final studio album by American singer-songwriter Jordan Pruitt. On July 22, 2008, the album was released to all Limited Too
stores only and in September the album was released on iTunes. On August 26, 2008 the album was given a physical release. The worldwide premiere of the album
was broadcast over Radio Disney on July 19, 2008 at 4:00 p.m. Pacific Time and 7:00 p.m. Eastern Time. The encore also aired on July 21, 2008 at 10:00 a.m.
Pacific Time and 1:00 p.m. Eastern Time. For unknown reasons, the album was removed from the iTunes Store on September 19, 2008.
</item 62>

<item 63>
Pure BS
Pure BS is the fourth studio album by American country music artist Blake Shelton, released in 2007 on Warner Bros. Records Nashville. It produced the singles
"Don't Make Me" and "The More I Drink". The album was re-released in 2008 with three bonus tracks, one of which — a cover of Michael Bublé's "Home" — was
released as a single, becoming Shelton's fourth Number One country hit. Of the eleven tracks, Shelton co-wrote three. The album has been certified Gold by RIAA.
</item 63>

<item 64>
Lennon–McCartney
Lennon -- McCartney was the songwriting partnership between English musicians John Lennon (9 October 1940 -- 8 December 1980) and Paul McCartney (born 18 June
1942) of the Beatles. It is one of the best known and most successful musical collaborations in history, with the Beatles selling over 600 million records,
tapes and CDs as of 2004. Between 1962 and 1969, the partnership published approximately 180 jointly credited songs, of which the vast majority were recorded by
the Beatles, forming the bulk of their catalogue.
</item 64>

<item 65>
Let Your Spirit Fly
"Let Your Spirit Fly" is a song performed by Jan Johansen and Pernilla Wahlgren in Sweden's preselection for the Eurovision Song Contest, Melodifestivalen 2003.
The song finished in second place.
</item 65>

<item 66>
My Heart (Lorrie Morgan album)
My Heart is the eighth studio album released by country music artist Lorrie Morgan. It features two chart singles: "Here I Go Again" (#72) and "Maybe Not
Tonight", a duet with Sammy Kershaw (#17). The latter song was also included on Kershaw's 1999 album "Maybe Not Tonight". The track "The Only Thing That Looks
Good on Me Is You" is a cover of a Bryan Adams song.
</item 66>

<item 67>
All the Fun
"All the Fun" is a song co-written and recorded by American country music artist Paul Overstreet. It was released in July 1989 as the third single from his
album "Sowin' Love". The song reached #5 on the "Billboard" Hot Country Singles & Tracks chart in November 1989. It was written by Overstreet and Taylor Dunn.
</item 67>

<item 68>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 68>

<item 69>
Desde El Principio
"Desde El Principio" also came to be the duo's final album for the Sony Music Entertainment label, a company they after a series of mergers in various forms had
been signed to for some fifteen years (CBS Records Spain, Epic Records Spain, CBS-Epic Spain, eventually a sublabel to Sony Music Spain, today a subsidiary to
the multinational Sony BMG Music Entertainment conglomerate). In 2006 Azúcar Moreno returned to their previous label EMI Music for the album "Bailando Con
Lola".
</item 69>

<item 70>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 70>

<item 71>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 71>

<item 72>
Take It to the Limit (Eagles song)
The song was written by Eagles' members Randy Meisner, Don Henley and Glenn Frey. Meisner, who sang lead on it, says the song began as his solo composition. As
it remained unfinished when time came for the One of These Nights album to be recorded, Henley and Frey assisted Meisner in completing it. Meisner's performance
of the song was popular with the audience in Eagles' concerts, but disputes over his reluctance to perform it would also directly lead to Meisner's departure
from the band.
</item 72>

<item 73>
What I'm For
What I'm For is the fifth studio album by American country music artist Pat Green. It was released on January 27, 2009 (see 2009 in country music) on BNA
Records, and produced by Dann Huff. The album is his second for BNA, and his eighth overall. Lead-off single "Let Me" has charted in the Top 20 on the Hot
Country Songs chart, peaking at No. 12.
</item 73>

<item 74>
Picture (song)
``Picture ''is a duet written by American music artists Kid Rock and Sheryl Crow, released on November 12, 2002 as the fourth single and ninth track from Kid
Rock's 2001 album Cocky. The original recording on the album is performed by Kid Rock and Sheryl Crow. Rock re-recorded the song for the radio with alternative
country singer Allison Moorer because Atlantic was initially unable to get the rights from Crow's label to release the album version as a single. When the
Moorer version was released, some radio stations began playing the Crow version instead, leading Billboard to credit the song variously to Kid Rock featuring
Sheryl Crow or Allison Moorer. The song was a commercial and critical success and was nominated for Vocal Event of The Year at the 2003 Country Music
Association awards.
</item 74>

<item 75>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 75>

<item 76>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 76>

<item 77>
Life, Love & Hope
Life, Love & Hope is the sixth studio album by American rock band Boston. It was released on December 3, 2013 by Frontiers Records, making it their first studio
album in eleven years. It is the first album released following the death of Brad Delp. Delp recorded vocals on the songs "Didn't Mean to Fall in Love", "Sail
Away", "Someone", and "Te Quiero Mia", the last of which being a re-arrangement of "I Had a Good Time", from "Corporate America".
</item 77>

<item 78>
EmArcy Records
EmArcy Records is a jazz record label founded in 1954 by Mercury Records, and today a European jazz label owned by Universal Music Group. The name is a phonetic
spelling of "MRC", the initials for Mercury Record Company.
</item 78>

<item 79>
Still Swingin'
Still Swingin' is a song by the American rock band Papa Roach released as the first single from their album "The Connection" on June 24, 2012. The single was
well received by the fans for the return of the rap-style vocals of the band's early work. The track was produced by Tylias, an indie dubstep and hip-hop
producer from the underground of the music scene. The embrace of this aggregate had polarized opinions, some calling it new and fresh to the songs and another
calling it an aberration of their style and even the band, but mostly it was well received. A music video was released on August 30 as lead singer Jacoby
Shaddix recovered from a vocal surgery.
</item 79>

<item 80>
Dream Walkin'
Dream Walkin' is the fourth studio album from American country music artist Toby Keith. His last studio album for Mercury Records before signing with Dreamworks
Records, it was certified gold by the RIAA for sales of 500,000 copies. The tracks "We Were in Love", "I'm So Happy I Can't Stop Crying", "Dream Walkin'", and
"Double Wide Paradise" were all released as singles. Respectively, these reached #2, #2, #5, and #40 on the Hot Country Songs charts, making this the first
studio album of Keith's career not to produce any Number One hits.
</item 80>

<item 81>
Flip Records (1994)
Flip Records is a Californian record label, started by Jordan Schur in 1994. Flip had distribution deals with other labels including Epic, Elektra and A&M until
Schur was named president of Geffen and issued through Geffen/Interscope. The label is known for the signing of popular nu metal bands such as Limp Bizkit,
Staind, Dope and Cold.
</item 81>

<item 82>
Thrill of a Lifetime (album)
Thrill of a Lifetime is the second album (and the last to feature Mark Free on vocals) by the American hard rock band King Kobra, released in 1986 by Capitol
Records. The album features "Iron Eagle (Never Say Die)", the theme song of the 1986 film "Iron Eagle".
</item 82>

<item 83>
Equity Music Group
Equity Music Group was an American country music record label founded in 2003 by singer Clint Black. The label was distributed by Koch Entertainment (now E1
Entertainment).
</item 83>

<item 84>
Flyin' the Koop
Flyin' the Koop is the second solo album by New Orleans drummer Stanton Moore. The album includes funk, rock and jazz. Moore's line-up for "Flyin' the Koop" is
in part a combination of musicians with whom he played at a "SuperJam" at Tipitina's during Jazz Fest 2000.
</item 84>

<item 85>
Aretha Franklin
After turning 18, Franklin confided to her father that she aspired to follow Sam Cooke to record pop music. Serving as her manager, C.L. agreed to the move and
helped to produce a two - song demo that soon was brought to the attention of Columbia Records, who agreed to sign her in 1960. Franklin was signed as a ``five
- percent artist ''. During this period, Franklin would be coached by choreographer Cholly Atkins to prepare for her pop performances. Before signing with
Columbia, Sam Cooke tried to persuade Franklin's father to have his label, RCA sign Franklin. He had also been courted by local record label owner Berry Gordy
to sign Franklin and her elder sister Erma to his Tamla label. Franklin's father felt the label was not established enough yet. Franklin's first Columbia
single,`` Today I Sing the Blues'', was issued in September 1960 and later reached the top ten of the Hot Rhythm & Blues Sellers chart.
</item 85>

<item 86>
Get Right with the Man
Get Right with the Man is the fourth studio album released by American musical duo Van Zant. It was released in 2005 by Columbia Records. It peaked at number 2
on the Top Country Albums chart, and was certified Gold by the RIAA. The album includes the singles "Help Somebody", "Nobody Gonna Tell Me What to Do" and
"Things I Miss the Most".
</item 86>

<item 87>
Heaven Help the Child
Heaven Help the Child is the 1973 album by country singer-songwriter Mickey Newbury. The album was Newbury's third consecutive release recorded at Cinderella
Studios. Noted for its dramatic remakes of four previous Newbury songs: "Sweet Memories", "Good Morning Dear" from "Harlequin Melodies", "Sunshine" from "Sings
His Own" and "San Francisco Mabel Joy" from "Looks Like Rain", the album is considered equal among Newbury's acclaimed "Looks Like Rain" and "Frisco Mabel Joy".
Apart from its definitive versions of three of Newbury's early songwriting hits, the album is also acclaimed for its title track, with its multi-generational
narrative, the haunting "Cortelia Clark," and the bluegrass classic "Why You Been Gone So Long." In his AllMusic review of the LP, Thom Jurek declares,
"Newbury, for the third time in as many recording sessions, came up with a record that defies categorization. And for the third time in a row, he had done the
impossible, created a masterpiece, a work of perfection."
</item 87>

<item 88>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 88>

<item 89>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 89>

<item 90>
Hints Allegations and Things Left Unsaid
Hints Allegations and Things Left Unsaid is the debut studio album by the American rock band Collective Soul. It was originally released on an indie label in
Atlanta called Rising Storm Records in 1993. The track "Shine" gained the band attention thanks to college radio. They later signed on with Atlantic Records and
the album was released on CD in 1994 under the Atlantic label.
</item 90>

<item 91>
Scott Gross
Scott Gross is an American musician, guitarist, composer, producer, audio engineer and writer known as a member of the band From Autumn To Ashes and owner and
founder of Hit And Run Studios in Long Island, New York. Before From Autumn To Ashes he was in a local band called Who's To Blame with Francis Mark. Gross was
one of the songwriters in From Autumn To Ashes and also wrote lyrics for the first two albums along with Perri and Mark.
</item 91>

<item 92>
Meteor Records
The label was not a success and by 1956 it was clear that the growing teenage rock 'n roll market was not buying Southern based blues. In 1957 Meteor Records
issued its last recording and the Bihari brothers consolidated their labels in Los Angeles. The last issue by Meteor was in late 1957. Although the label did
not succeed economically, it was an innovative effort on the part of the Bihari brothers to broaden the musical base.
</item 92>

<item 93>
Lee Aaron (album)
Lee Aaron is the self-titled fourth studio album by singer Lee Aaron, released on 17 February 1987 through Attic Records; a remastered edition was reissued in
2002 through Unidisc Music. It is Aaron's third-highest charting album, reaching No. 39 on the Canadian albums chart and remaining on that chart for seventeen
weeks, as well as reaching the top 60 in three other countries. Two singles reached the Canadian singles chart: "Only Human" at No. 44 and "Goin' Off the Deep
End" at No. 93.
</item 93>

<item 94>
Where the Fast Lane Ends
Where the Fast Lane Ends is the 12th country studio album by the American country music group The Oak Ridge Boys, released via MCA Records in 1987. The album
features the singles "This Crazy Love" and "It Takes a Little Rain (To Make Love Grow)".
</item 94>

<item 95>
End of the Line (Traveling Wilburys song)
``End of the Line ''is the last track from the Traveling Wilburys' first album, Volume 1, released in 1988. It was also issued as the band's second single, in
January 1989. The song's riding - on - the - rails rhythm suggests its theme and the on - the - move nature of the group. It features all the Wilburys
(excluding Bob Dylan, who was on tour at the time) as lead singers; George Harrison, Jeff Lynne and Roy Orbison sing the choruses in turn, while Tom Petty sings
the verses. The song was mainly written by Harrison and was assigned to his publishing company. In keeping with the collaborative concept behind the Wilburys
project, however, all five members received a songwriting credit.
</item 95>

<item 96>
My Baby's Got Good Timing
"My Baby's Got Good Timing" is a song co-written and recorded by American country music artist Dan Seals. It was released in October 1984 as the second single
from his album "San Antone". It peaked at #2, thus becoming his first top 5 hit. The song was written by Seals and Bob McDill.
</item 96>

<item 97>
Courtesy of the Red, White and Blue (The Angry American)
``Courtesy of the Red, White and Blue (The Angry American) ''is a song written and recorded by American country music artist Toby Keith. The song was written in
late 2001, and was inspired by Keith's father's death in March 2001, as well as the September 11, 2001 attacks on the United States later that year. It was
released in May 2002 as the lead single from the album, Unleashed. The song topped the Billboard Hot Country Singles & Tracks chart and reached number 25 on the
Billboard Hot 100 chart becoming his biggest solo hit on that chart.
</item 97>

<item 98>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 98>

<item 99>
Top Gun Anthem
``Top Gun Anthem ''is an instrumental rock composition and the theme for the 1986 film Top Gun. Harold Faltermeyer wrote the music. Steve Stevens played guitar
on the recording. In the film, the full song is heard in the film's ending scene.
</item 99>

<item 100>
Gavin Bradley
Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto who has worked with artists like Nelly Furtado, Tori Amos and Jane
Siberry. Fusing acoustic and electronic elements, his work is identifiable for its signature "warm" piano sound and live strings mixed with filtered
synthesizers and other electronic manipulations . Besides production, Bradley is a solo recording artist. His debut album 'Deep Freeze' was released on UMI
Records in 2006.
</item 100>
=== END ITEM id=6c1801a66c6a8638 ===

=== ITEM id=e373449af2fb4761 ===
Gold sentences and facts:
Sentence 0: The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened a silversmith's business after his retirement from the game.
  Fact 0.0: The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final.
  Fact 0.1: The Trophy was never recovered, despite a £10 reward.
  Fact 0.2: According to the Police, the Trophy was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning.
  Fact 0.3: According to the Police, cash was taken from a drawer along with the Trophy.
  Fact 0.4: The cup was replaced by a copy of the original.
  Fact 0.5: The copy of the cup was made by Howard Vaughton.
  Fact 0.6: Howard Vaughton is the former Aston Villa player and England international.
  Fact 0.7: Howard Vaughton had opened a silversmith's business after his retirement from the game.
Sentence 1: Arthur James (January 1855 – June 1911) was an English footballer who played as an outside right for Small Heath Alliance, later to become Birmingham City, from the foundation of the club in 1875 until his career was ended by injury in 1887.
  Fact 1.0: Arthur James (January 1855 – June 1911) was an English footballer.
  Fact 1.1: Arthur James played as an outside right for Small Heath Alliance.
  Fact 1.2: Small Heath Alliance later became Birmingham City.
  Fact 1.3: Arthur James played for Small Heath Alliance from the foundation of the club in 1875.
  Fact 1.4: Arthur James's career was ended by injury in 1887.
Sentence 2: Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup 1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final 27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
  Fact 2.0: In the match table, on 5 November 1887 at Wellington Road, home team Aston Villa beat the away side 4-0 in the FA Cup 2nd Round.
  Fact 2.1: On 23 March 1901 at Muntz Street, Small Heath drew 0-0 in the FA Cup Quarter Final.
  Fact 2.2: On 27 March 1901 at Villa Park, Aston Villa beat Small Heath 1-0 in the FA Cup Quarter Final replay.
  Fact 2.3: On 23 May 1963 at St Andrew's, Birmingham City beat Aston Villa 3-1 in the League Cup Final 1st leg, with attendance 31,850.
  Fact 2.4: On 27 May 1963 at Villa Park, Aston Villa drew 0-0 with Birmingham City in the League Cup Final 2nd leg, with attendance 37,921.
  Fact 2.5: On 27 September 1988 at St Andrew's, Birmingham City lost 0-2 to Aston Villa in the League Cup 2nd Round 1st leg.
  Fact 2.6: On 12 October 1988 at Villa Park, Aston Villa beat Birmingham City 5-0 in the League Cup 2nd Round 2nd leg.
  Fact 2.7: On 9 November 1988 at Villa Park, Aston Villa beat Birmingham City 6-0 in the Full Members Cup 1st Round, with attendance 8,324.
  Fact 2.8: On 21 September 1993 at St Andrew's, Birmingham City lost 0-1 to Aston Villa in the League Cup 2nd Round 1st leg, with attendance 27,815.
  Fact 2.9: On 6 October 1993 at Villa Park, Aston Villa beat Birmingham City 1-0 in the League Cup 2nd Round 2nd leg, with attendance 35,856.
  Fact 2.10: On 1 December 2010 at St Andrew's, Birmingham City beat Aston Villa 2-1 in the League Cup Quarter Final, with attendance 27,679.
  Fact 2.11: On 22 September 2015 at Villa Park, Aston Villa beat Birmingham City 1-0 in the League Cup 3rd Round, with attendance 34,442.

Retrieved items:
<item 1>
1872 FA Cup Final
The 1872 FA Cup Final was a football match between Wanderers and Royal Engineers on 16 March 1872 at Kennington Oval in London. It was the final of the first
staging of the Football Association Challenge Cup (known in the modern era as the FA Cup), which became the primary cup competition in English football and the
oldest football competition in the world. Fifteen teams entered the competition in its first season and, due to the rules in place at the time, Wanderers
reached the final having won only one match in the four preceding rounds. In the semi-finals, they drew with the Scottish club Queen's Park, but reached the
final when the Scots withdrew from the competition as they could not afford to return to London for a replay.
</item 1>

<item 2>
1976 FA Cup Final
United had finished third in the First Division that season, and were strong favourites, while unfancied Southampton had finished sixth in the Second Division.
In one of the biggest shocks in the history of the final, Southampton won 1 -- 0 through an 83rd - minute goal from Bobby Stokes. It was the first time
Southampton won a major trophy.
</item 2>

<item 3>
1914 FA Cup Final
The 1914 FA Cup Final was a football match between Burnley and Liverpool on 25 April 1914 at Crystal Palace, London. It was the final match of the 1913–14 FA
Cup, the 43rd season of the country's primary cup competition, the Football Association Challenge Cup, better known as the FA Cup. Both teams were appearing in
their first final.
</item 3>

<item 4>
Everton F.C.
Formed in 1878, Everton were founding members of The Football League in 1888 and won their first league championship two seasons later. Following four league
titles and two FA Cup wins, Everton experienced a lull in the immediate post World War Two period until a revival in the 1960s which saw the club win two league
championships and an FA Cup. The mid-1980s represented their most recent period of sustained success, with two League Championship successes, an FA Cup, and the
1985 European Cup Winners' Cup. The club's most recent major trophy was the 1995 FA Cup. The club's supporters are known as Evertonians.
</item 4>

<item 5>
Manchester United F.C.
Despite major signings, including Joe Jordan, Gordon McQueen, Gary Bailey, and Ray Wilkins, the team failed to achieve any significant results; they finished in
the top two in 1979–80 and lost to Arsenal in the 1979 FA Cup Final. Sexton was dismissed in 1981, even though the team won the last seven games under his
direction. He was replaced by Ron Atkinson, who immediately broke the British record transfer fee to sign Bryan Robson from West Bromwich Albion. Under
Atkinson, Manchester United won the FA Cup twice in three years – in 1983 and 1985. In 1985–86, after 13 wins and two draws in its first 15 matches, the club
was favourite to win the league, but finished in fourth place. The following season, with the club in danger of relegation by November, Atkinson was dismissed.
</item 5>

<item 6>
Second City derby
Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small
Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League
Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League
Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup
1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,
</item 6>

<item 7>
History of Arsenal F.C. (1966–present)
The 2016 / 17 season was one of Arsenal's most testing for competitions in Europe, having taken a race with Liverpool and Manchester City to the final day of
the season. Despite winning 3 - 1 against Everton, results elsewhere meant they only finished fifth, missing out on a Champions League spot for the first time
in two decades. However Arsenal won the FA Cup Final 2 - 1 against Chelsea. This was their third win in four seasons and made them the most successful club in
the history of the competition.
</item 7>

<item 8>
FA Cup
The final has never been contested by two teams from outside the top division and there have only been eight winners who weren't in the top flight: Notts County
(1894); Tottenham Hotspur (1901); Wolverhampton Wanderers (1908); Barnsley (1912); West Bromwich Albion (1931); Sunderland (1973), Southampton (1976) and West
Ham United (1980). With the exception of Tottenham, these clubs were all playing in the second tier (the old Second Division) - Tottenham were playing in the
Southern League and were only elected to the Football League in 1908, meaning they are the only non-league winners of the FA Cup. Other than Tottenham's
victory, only 24 finalists have come from outside English football's top tier, with a record of 7 wins and 17 runners-up: and none at all from the third tier or
lower, Southampton (1902) being the last finalist from outside the top two tiers.
</item 8>

<item 9>
Arthur James (footballer)
Arthur James (January 1855 – June 1911) was an English footballer who played as an outside right for Small Heath Alliance, later to become Birmingham City, from
the foundation of the club in 1875 until his career was ended by injury in 1887.
</item 9>

<item 10>
1894–95 FA Cup
The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered
despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash
from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened
a silversmith's business after his retirement from the game.
</item 10>
=== END ITEM id=e373449af2fb4761 ===

=== ITEM id=2c459ecec682a106 ===
Gold sentences and facts:
Sentence 0: Melissa & Joey Genre Sitcom Created by David Kendall Bob Young Starring Melissa Joan Hart Joey Lawrence Taylor Spreitler Nick Robinson Theme music composer Joey Lawrence & Matthew Gerrard Opening theme ``Stuck With Me '', performed by Joey Lawrence Composer (s) Danny Lux Michael Reola Country of origin United States Original language (s) English No. of seasons No. of episodes 104 (list of episodes) Production Executive producer (s) David Kendall Bob Young Melissa Joan Hart Joey Lawrence Paula Hart John Ziffren Seth Kurland Producer (s) Ken Ornstein Sarah Jane Cunningham Suzie V. Freeman David Hartle Brenda Hsueh Camera setup Multi-camera Running time 22 minutes Production company (s) Hartbreak Films JL Veritas ABC Family Original Productions Distributor Disney -- ABC Domestic Television Release Original network ABC Family Picture format HDTV 1080i Audio format Dolby Digital 5.1 Original release August 17, 2010 (2010 - 08 - 17) -- August 5, 2015 (2015 - 08 - 05) External links Official website freeform.go.com/shows/melissa-joey
  Fact 0.0: Melissa & Joey is a sitcom
  Fact 0.1: Melissa & Joey was created by David Kendall and Bob Young
  Fact 0.2: Melissa & Joey stars Melissa Joan Hart, Joey Lawrence, Taylor Spreitler, and Nick Robinson
  Fact 0.3: The theme music of Melissa & Joey was composed by Joey Lawrence and Matthew Gerrard
  Fact 0.4: The opening theme of Melissa & Joey is 'Stuck With Me', performed by Joey Lawrence
  Fact 0.5: The composers of Melissa & Joey's music are Danny Lux and Michael Reola
  Fact 0.6: Melissa & Joey originated in the United States
  Fact 0.7: Melissa & Joey's original language is English
  Fact 0.8: Melissa & Joey has 104 episodes
  Fact 0.9: The executive producers of Melissa & Joey include David Kendall, Bob Young, Melissa Joan Hart, Joey Lawrence, Paula Hart, John Ziffren, and Seth Kurland
  Fact 0.10: The producers of Melissa & Joey include Ken Ornstein, Sarah Jane Cunningham, Suzie V. Freeman, David Hartle, and Brenda Hsueh
  Fact 0.11: Melissa & Joey uses a multi-camera setup
  Fact 0.12: Each episode of Melissa & Joey runs 22 minutes
  Fact 0.13: Melissa & Joey's production companies are Hartbreak Films, JL Veritas, and ABC Family Original Productions
  Fact 0.14: Melissa & Joey is distributed by Disney-ABC Domestic Television
  Fact 0.15: Melissa & Joey originally aired on ABC Family
  Fact 0.16: Melissa & Joey is presented in HDTV 1080i picture format
  Fact 0.17: Melissa & Joey's audio format is Dolby Digital 5.1
  Fact 0.18: Melissa & Joey was originally released from August 17, 2010 to August 5, 2015
  Fact 0.19: Melissa & Joey's official website is freeform.go.com/shows/melissa-joey
Sentence 1: Pulse is a 1988 American science-fiction horror film written and directed by Paul Golding, drawing influence from previous works of science fiction and horror, and starring Cliff De Young, Roxanne Hart, Joseph Lawrence, and Matthew Lawrence. The film's title refers to a highly aggressive and intelligent pulse of electricity that terrorizes the occupants of a suburban house in Los Angeles, California. The film was produced through Columbia Pictures and the Aspen Film Society and distributed by Columbia Pictures. The titular Pulse and its accompanying elements were designed by Cinema Research.
  Fact 1.0: Pulse is a 1988 American science-fiction horror film
  Fact 1.1: Pulse was written and directed by Paul Golding
  Fact 1.2: Pulse draws influence from previous works of science fiction and horror
  Fact 1.3: Pulse stars Cliff De Young, Roxanne Hart, Joseph Lawrence, and Matthew Lawrence
  Fact 1.4: The title Pulse refers to a highly aggressive and intelligent pulse of electricity
  Fact 1.5: The pulse of electricity in Pulse terrorizes the occupants of a suburban house in Los Angeles, California
  Fact 1.6: Pulse was produced through Columbia Pictures and the Aspen Film Society
  Fact 1.7: Pulse was distributed by Columbia Pictures
  Fact 1.8: The titular Pulse and its accompanying elements were designed by Cinema Research

Retrieved items:
<item 1>
Joey (Concrete Blonde song)
``Joey ''is the ninth track from Concrete Blonde's third and most successful album Bloodletting. The song was released in 1990 and was written and sung by
Johnette Napolitano. One interpretation is that the song is about a photographer (Joey Mas) who is in love with alcohol. Napolitano mentioned in her book Rough
Mix that the song was written about her relationship with Marc Moreland of the band Wall of Voodoo (who would eventually die of kidney failure following a liver
transplant). The song was written in a cab on the way to a photo studio in Philadelphia; it was the last vocal recorded on the album due to Napolitano's
reluctance to record the lyrics, which were hard for her to deal with.
</item 1>

<item 2>
Joey Johnson (Days of Our Lives)
Joey Johnson is a fictional character from Days of Our Lives, an American soap opera on the NBC network, currently portrayed by James Lastovic. Introduced in
2008, Joey was created by head writers Dena Higley and Victor Gialanella as the youngest child of supercouple, Steve ``Patch ''Johnson and Kayla Brady (Stephen
Nichols and Mary Beth Evans). The role was originated by siblings Brody and Jonas -- who vacated the role in 2009 when the character was written out. Child
actor, Jadon Wells appeared in the role of Joey on a recurring basis from 2012 to 2014. In 2015, the character was rapidly aged to 16 when Lastovic stepped into
the role. Joey returns having skipped out on boarding school suffering from abandonment issues. It is later revealed that Joey has secretly been conspiring with
Ava Vitali (Tamara Braun) to orchestrate Patch and Kayla's reunion. Unbeknownst to Joey, Ava is his father's ex-lover and has caused quite a bit of trouble for
Kayla and the rest of the Brady family.
</item 2>

<item 3>
List of Melissa & Joey episodes
"Melissa & Joey" is an American television sitcom starring Melissa Joan Hart and Joey Lawrence. The series revolves around Melanie "Mel" Burke (Hart), an
up-and-coming local politician who hires Joseph "Joe" Longo (Lawrence), a recently divorced commodities broker, as the nanny for her niece and nephew. The
series premiered on August 17, 2010 on ABC Family.
</item 3>

<item 4>
Joshua Gomez
Joshua Eli Gomez (born November 20, 1975) is an American actor best known for his role as Morgan Grimes on "Chuck". He is the younger brother of actor Rick
Gomez. Gomez appeared in a recurring role in the CBS series "Without a Trace" as computer tech James Mackeroy. He appeared in a series of IBM commercials, a
series of Wendy's commercials (Ranch Tooth), and a commercial for Garmin. He also made a cameo on "Freddy's Nightmares". He played Sammy Stinger in "Bring It On
Again", 2004.
</item 4>

<item 5>
Christopher Masterson
Christopher Kennedy Masterson (born January 22, 1980) is an American actor and disc jockey known best for his role as Francis on Malcolm in the Middle. He is
the younger brother of That '70s Show cast member Danny Masterson, older brother of The Walking Dead cast member Alanna Masterson, and older brother of Last Man
Standing cast member Jordan Masterson.
</item 5>

<item 6>
Barney Stinson
Barney has three half - siblings: James (played by Wayne Brady), from his mother's side, a gay African American who is married to a man, with whom he has an
adopted son and daughter (as revealed in the season seven episode ``The Rebound Girl ''); Carly (played by Ashley Benson), a university student from his
father's side with whom Ted has a one - night stand in`` Ring Up!'', and Jerome Jr. (JJ), from his father's side, who is 11. He also has a female cousin named
Leslie, with whom he accidentally grinds in a nightclub, as seen in the episode ``Okay Awesome ''.
</item 6>

<item 7>
The Suite Life on Deck
The show's theme song, ``Livin 'the Suite Life, ''was written by John Adair and Steve Hampton (who also wrote the themes for fellow Disney Channel series The
Suite Life of Zack & Cody, Phil of the Future, and Wizards of Waverly Place, as well as the theme for the ABC Kids series Power Rangers: RPM), with music
composed by Gary Scott (who also composed the music cues to signal scene changes and promo breaks, some of which are styled similarly to the theme), and is
performed by British singer Steve Rushton (who is only credited for performing the theme in the second season).
</item 7>

<item 8>
Melissa & Joey
Melissa & Joey Genre Sitcom Created by David Kendall Bob Young Starring Melissa Joan Hart Joey Lawrence Taylor Spreitler Nick Robinson Theme music composer Joey
Lawrence & Matthew Gerrard Opening theme ``Stuck With Me '', performed by Joey Lawrence Composer (s) Danny Lux Michael Reola Country of origin United States
Original language (s) English No. of seasons No. of episodes 104 (list of episodes) Production Executive producer (s) David Kendall Bob Young Melissa Joan Hart
Joey Lawrence Paula Hart John Ziffren Seth Kurland Producer (s) Ken Ornstein Sarah Jane Cunningham Suzie V. Freeman David Hartle Brenda Hsueh Camera setup
Multi-camera Running time 22 minutes Production company (s) Hartbreak Films JL Veritas ABC Family Original Productions Distributor Disney -- ABC Domestic
Television Release Original network ABC Family Picture format HDTV 1080i Audio format Dolby Digital 5.1 Original release August 17, 2010 (2010 - 08 - 17) --
August 5, 2015 (2015 - 08 - 05) External links Official website freeform.go.com/shows/melissa-joey
</item 8>

<item 9>
Mr. Lawrence
Douglas Lawrence Osowski, credited as Mr. Lawrence and sometimes Doug Lawrence, is an American voice actor, writer, director, comedian, and storyboard artist.
He is known for his work as a writer and actor for the animated series Rocko's Modern Life and SpongeBob SquarePants.
</item 9>

<item 10>
Melissa & Joey
Melissa & Joey is an American sitcom television series starring Melissa Joan Hart and Joey Lawrence that aired for four seasons between 2010 and 2015 on ABC
Family (now Freeform). The series follows local politician Mel Burke (Hart) and Joe Longo (Lawrence), whom Mel hires to look after her niece Lennox Scanlon
(Taylor Spreitler) and nephew Ryder Scanlon (Nick Robinson) after a Ponzi scheme leaves Joe broke.
</item 10>
=== END ITEM id=2c459ecec682a106 ===
