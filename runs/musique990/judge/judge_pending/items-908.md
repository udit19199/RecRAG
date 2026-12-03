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

=== ITEM id=7bea580ca014f656 ===
Gold sentences and facts:
Sentence 0: "Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
  Fact 0.0: "Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen.
  Fact 0.1: "Never Gonna Fall in Love Again" was released as the second single from Carmen's self-titled debut solo album.
  Fact 0.2: "Never Gonna Fall in Love Again" peaked at number 11 on the US Billboard Hot 100 chart in June 1976.
  Fact 0.3: "Never Gonna Fall in Love Again" remained in the Top 40 for ten weeks.
  Fact 0.4: "Never Gonna Fall in Love Again" reached number one on the Billboard Easy Listening chart.
  Fact 0.5: In Canada, "Never Gonna Fall in Love Again" was a number-one hit on both charts.
Sentence 1: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 1.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina.
  Fact 1.1: Gold Hill is near the Cabarrus County line.
  Fact 1.2: Gold Hill is situated near the Yadkin River.
  Fact 1.3: Gold Hill is served by U.S. Highway 52 and Old Beatty Ford Road.
  Fact 1.4: Gold was found in Gold Hill, a small town outside Salisbury, in the 19th century.
Sentence 2: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 2.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States.
  Fact 2.1: The population of Cleveland was 871 at the 2010 census.
Sentence 3: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 3.0: The Definitive Collection is a 1997 greatest hits compilation album.
  Fact 3.1: The Definitive Collection compiles all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen.
  Fact 3.2: The Definitive Collection features five hits by the Raspberries.
  Fact 3.3: The Raspberries are a power pop group which Eric Carmen led in the early 1970s.
  Fact 3.4: The Definitive Collection contains Eric Carmen's versions of two major hits which he wrote for Shaun Cassidy.
  Fact 3.5: The Definitive Collection contains two popular songs from the movie "Dirty Dancing".
  Fact 3.6: The Definitive Collection contains Eric Carmen's greatest hit, "All By Myself".

Retrieved items:
<item 1>
You've Got to Hide Your Love Away
``You've Got to Hide Your Love Away ''is a song by English rock band the Beatles. It was written and sung by John Lennon (credited to Lennon -- McCartney) and
released on the album Help! in August 1965.
</item 1>

<item 2>
All the Fun
"All the Fun" is a song co-written and recorded by American country music artist Paul Overstreet. It was released in July 1989 as the third single from his
album "Sowin' Love". The song reached #5 on the "Billboard" Hot Country Singles & Tracks chart in November 1989. It was written by Overstreet and Taylor Dunn.
</item 2>

<item 3>
Perfect Night: Live in London
Perfect Night: Live in London is an acoustic live album by Lou Reed recorded during the Meltdown '97 festival. It includes a version of the Velvet Underground's
"I'll Be Your Mirror", originally sung by Nico. The album includes two songs, "Talking Book" and "Into The Divine" from the 1996 play "Time Rocker" Lou's
collaboration with Robert Wilson (direction and design), and Darryl Pinckney (text). The cover photograph was taken by Timothy Greenfield-Sanders. In Australia,
the 2-CD tour edition of Reed's album "Ecstasy" included "Perfect Night" as the second disc.
</item 3>

<item 4>
Big Girls Don't Cry (Lynn Anderson song)
"Big Girls Don't Cry" is a single by American country music artist Lynn Anderson. Released in July 1968, it was the first single from her album "Big Girls Don't
Cry". The song peaked at number 12 on the "Billboard" Hot Country Singles chart. It also reached number 1 on the "RPM" Country Tracks chart in Canada.
</item 4>

<item 5>
I Feel Lucky
"I Feel Lucky" is a song co-written and recorded by American country artist Mary Chapin Carpenter. It was released in May 1992 as the first single from the
album "Come On Come On". The song reached number 4 on the "Billboard" Hot Country Singles & Tracks chart. The Chipettes recorded a cover of this song for the
1992 album "Chipmunks in Low Places". It was written by Carpenter and Don Schlitz.
</item 5>

<item 6>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 6>

<item 7>
Give My Love to Rose
Give My Love to Rose is a country song by Johnny Cash, which he recorded together with the Tennessee Two at Sun Records under the production of Sam Phillips in
1957. The song was released in August of the same year as the B - side of the single ``Home of the Blues ''(Sun 279), which reached No. 3 in the Country Jockey
charts and No. 5 in the Country & Western Chart.`` Give My Love To Rose'' reached No. 13 in the Country & Western Chart.
</item 7>

<item 8>
Take It to the Limit (Eagles song)
The song was written by Eagles' members Randy Meisner, Don Henley and Glenn Frey. Meisner, who sang lead on it, says the song began as his solo composition. As
it remained unfinished when time came for the One of These Nights album to be recorded, Henley and Frey assisted Meisner in completing it. Meisner's performance
of the song was popular with the audience in Eagles' concerts, but disputes over his reluctance to perform it would also directly lead to Meisner's departure
from the band.
</item 8>

<item 9>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 9>

<item 10>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 10>

<item 11>
Where the Fast Lane Ends
Where the Fast Lane Ends is the 12th country studio album by the American country music group The Oak Ridge Boys, released via MCA Records in 1987. The album
features the singles "This Crazy Love" and "It Takes a Little Rain (To Make Love Grow)".
</item 11>

<item 12>
Don't Wanna Fall in Love
``Do n't Wanna Fall in Love ''Single by Jane Child from the album Jane Child Released February 10, 1990 (USA) April 11, 1990 (UK) Format CD single Recorded 1988
- 1989 Genre R&B, synthpop, new jack swing Length 4: 07 Label Warner Bros. Songwriter (s) Jane Child Producer (s) Jane Child Jane Child singles chronology``
Welcome to the Real World'' (1990) ``Do n't Wanna Fall in Love ''(1990)`` Welcome to the Real World (reissue)'' (1990) ``Welcome to the Real World ''(1990)`` Do
n't Wanna Fall in Love'' (1990) ``Welcome to the Real World (reissue) ''(1990)
</item 12>

<item 13>
Four Strong Winds
Neil Young recorded the song for his 1978 album Comes a Time, with harmony vocals from Nicolette Larson, and on The Band's The Last Waltz. It has received
significant airplay over album oriented rock and classic rock radio stations and has become part of Young's concert repertoire, including featured performances
during Young's yearly appearances at Farm Aid benefit concerts.
</item 13>

<item 14>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 14>

<item 15>
My Heart (Lorrie Morgan album)
My Heart is the eighth studio album released by country music artist Lorrie Morgan. It features two chart singles: "Here I Go Again" (#72) and "Maybe Not
Tonight", a duet with Sammy Kershaw (#17). The latter song was also included on Kershaw's 1999 album "Maybe Not Tonight". The track "The Only Thing That Looks
Good on Me Is You" is a cover of a Bryan Adams song.
</item 15>

<item 16>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 16>

<item 17>
I Cross My Heart
``I Cross My Heart ''Single by George Strait from the album Pure Country B - side`` You're Right, I'm Wrong'' Released September 28, 1992 Recorded April 16,
1992 Genre Country Length 3: 30 Label MCA Nashville 54478 Songwriter (s) Steve Dorff, Eric Kaz Producer (s) Tony Brown George Strait singles chronology ``So
Much Like My Dad ''(1992)`` I Cross My Heart'' (1992) ``Heartland ''(1993)`` So Much Like My Dad'' (1992) ``I Cross My Heart ''(1992)`` Heartland'' (1993)
</item 17>

<item 18>
Lovin' All Night
"Lovin' All Night" is a song written and performed by American country music artist Rodney Crowell. It was released in March 1992 as the first single from his
album "Life Is Messy". The song peaked at number 10 on the Billboard Hot Country Singles and Tracks chart.
</item 18>

<item 19>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 19>

<item 20>
Heart Like Mine
"Heart Like Mine" is a song co-written and recorded by American country music artist Miranda Lambert. It was released in January 2011 as the fifth and final
single from her 2009 album "Revolution". Lambert co-wrote this song with Ashley Monroe and Travis Howard.
</item 20>

<item 21>
Love Hurts
The song was introduced in December 1960 as an album track on A Date with The Everly Brothers, but was never released as a single (A-side or B - side) by the
Everlys. The first hit version of the song was by Roy Orbison, who earned Australian radio play, hitting the Top Five of that country's singles charts in 1961.
A recording by Emmylou Harris and Gram Parsons was included on Parsons' posthumously released Grievous Angel album. After Parsons' 1973 death, Harris made the
song a staple of her repertoire, and has included it in her concert set lists from the 1970s to the present. Harris has since re-recorded the song twice.
</item 21>

<item 22>
'Til I Gain Control Again
``'Til I Gain Control Again ''is a country song written by Rodney Crowell and originally recorded by Emmylou Harris in 1975. The song was included on her 1975
studio album Elite Hotel and was performed by Alison Krauss in 2016 as part of a tribute album to Harris titled: The Life & Songs of Emmylou Harris. The song
was covered by Willie Nelson on his`` Greatest Hits (& Some That Will Be)'', a compilation album by country artist Willie Nelson released in 1981 as a double -
LP. The song was later covered by Crystal Gayle in 1982 and Blue Rodeo in 1993. Crowell recorded his own version of the song on his 1981 self - titled album. It
was also covered by Van Morrison on his Pay the Devil Album out in 2006. The gothic band This Mortal Coil covered this song on their album Blood released on
April 22, 1991.
</item 22>

<item 23>
One Last Time (Ariana Grande song)
The music video was filmed in early January 2015 and it also stars Matt Bennett, who was also Grande's co-star from the Nickelodeon sitcom Victorious. Max
Landis also confirmed that one of the voices of the news reporters in the beginning of the video was actress Elizabeth Gillies, who also co-starred in
Victorious with Grande and Bennett. Gillies previously appeared Grande's music video for her single ``Right There ''(2013). Around that time, Max Landis
revealed`` One Last Time'' as Grande's next single after tweeting, ``Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather
family and lovers close, one... last... time ''. The lyric video for`` One Last Time'' was released on Grande's official Vevo on February 6, 2015, at the same
time it was announced that the music video was finished. On February 12, 2015, three days before the release of the music video, Grande released a teaser of the
music video via Instagram.
</item 23>

<item 24>
Love Someone Like Me
"Love Someone Like Me" is a song co-written and recorded by American country music artist Holly Dunn. It was released in May 1987 as the first single from the
album "Cornerstone". The song reached #2 on the "Billboard" Hot Country Singles & Tracks chart. The song was written by Dunn and Radney Foster.
</item 24>

<item 25>
Blooming Grove, Ohio
Blooming Grove is an unincorporated community in northeastern North Bloomfield Township, Morrow County, Ohio, United States. The community is located at the
junction of State Route 97 and Morrow County Road 20. The nearest city is Galion, Ohio, located to the northwest. Mount Gilead, the county seat of Morrow
County, is located southwest of Blooming Grove on State Route 61.
</item 25>

<item 26>
Where Will I Be Now
"Where Will I Be Now" is a pop single by the Bay City Rollers. It was the first of three singles released from their 1978 album "Strangers in the Wind". The
tune, written by British songwriter Chris East and featuring a lead vocal by Les McKeown, is an uptempo song with a heavily-orchestrated disco-style
arrangement. It was released as a 7" vinyl single in Japan, Germany, and the United States.
</item 26>

<item 27>
Dream Walkin'
Dream Walkin' is the fourth studio album from American country music artist Toby Keith. His last studio album for Mercury Records before signing with Dreamworks
Records, it was certified gold by the RIAA for sales of 500,000 copies. The tracks "We Were in Love", "I'm So Happy I Can't Stop Crying", "Dream Walkin'", and
"Double Wide Paradise" were all released as singles. Respectively, these reached #2, #2, #5, and #40 on the Hot Country Songs charts, making this the first
studio album of Keith's career not to produce any Number One hits.
</item 27>

<item 28>
Richmond, Virginia
From earliest days, Virginia, and Richmond in particular, have welcomed live theatrical performances. From Lewis Hallam's early productions of Shakespeare in
Williamsburg, the focus shifted to Richmond's antebellum prominence as a main colonial and early 19th century performance venue for such celebrated American and
English actors as William Macready, Edwin Forrest, and the Booth family. In the 20th century, Richmonders' love of theater continued with many amateur troupes
and regular touring professional productions. In the 1960s a small renaissance or golden age accompanied the growth of professional dinner theaters and the
fostering of theater by the Virginia Museum, reaching a peak in the 1970s with the establishment of a resident Equity company at the Virginia Museum Theater
(now the Leslie Cheek) and the birth of Theatre IV, a company that continues to this day.
</item 28>

<item 29>
The One That Got Away (Katy Perry song)
Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song
positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah
Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang
makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer
- songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty
Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected.
</item 29>

<item 30>
Chasing Cars
The song was featured in the 2016 documentary Holy Hell about the 1980s West Hollywood cult Buddhafield and its allegedly manipulative and abusive leader. The
song plays on toward the end of the documentary as ex-members of the cult are seen dancing in a field and while crying. The song is referenced by Ed Sheeran in
his song ``All of the Stars ''. Grey's Anatomy Season 7, Episode 18,`` Song Beneath the Song'', featured characters singing ``Chasing Cars ''in a musical
episode.
</item 30>

<item 31>
All by Myself
``All by Myself ''is a song by American artist Eric Carmen released in 1975. The verse is based on the second movement (Adagio sostenuto) of Sergei
Rachmaninoff's Piano Concerto No. 2 in C minor, Opus 18. The chorus is borrowed from the song`` Let's Pretend'', which Carmen wrote and recorded with the
Raspberries in 1972.
</item 31>

<item 32>
Don't Stop Believin'
``Do n't Stop Believin '''was recorded by the cast of American television series, Glee. It is the first single released from the soundtrack of the series, Glee:
The Music, Volume 1 and was performed on the first episode of the initial season,`` Pilot''. A portion of the song was performed again in the episode ``The
Rhodes Not Taken ''. A second version was performed by the cast in the first season's finale episode,`` Journey to Regionals'', for the glee club's Regionals
competition; it is included in the EP soundtrack, Glee: The Music, Journey to Regionals. A third version was performed by Lea Michele as Rachel Berry in the
nineteenth episode of the fourth season of the show, ``Sweet Dreams ''; it was released as a single April 23, 2013. A fourth version was performed in the 2014
episode`` New Directions''. The Glee arrangement was adapted from Petra Haden's version. The ``Regionals Version ''earned a nomination for Grammy Award for Best
Pop Performance by a Duo or Group with Vocals for the 2011 ceremony.
</item 32>

<item 33>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 33>

<item 34>
Mississippi Joe Callicott
Callicott was born in Nesbit, Mississippi, United States. In 1929 he played second guitar in Garfield Akers' duet recording, "Cottonfield Blues". His "Love Me
Baby Blues" has been covered by various artists, e.g. (under the title of "France Chance") by Ry Cooder. Arhoolie Records recorded Callicott commercially in the
mid-1960s. Some of his 1967 recordings (recorded by the music historian, George Mitchell) were re-released in 2003, on the Fat Possum record label. His best
known recordings are "Great Long Ways From Home" and "Hoist Your Window and Let Your Curtain Down". Callicott also recorded, as noted by one music journalist,
"his lilting "Fare Thee Well Blues.""
</item 34>

<item 35>
Rest Your Love on Me
``Rest Your Love on Me ''is a country ballad performed by the Bee Gees written and sung by Barry Gibb. It was the B - side of the US No. 1 hit`` Too Much
Heaven''.
</item 35>

<item 36>
My Next Broken Heart
"My Next Broken Heart" is a song co-written and recorded by American country music duo Brooks & Dunn. It was released in September 1991 as the second single
from their debut album "Brand New Man". The song was their second straight Number One single on the country charts. It was written by Kix Brooks, Don Cook and
Ronnie Dunn.
</item 36>

<item 37>
Same Old Lang Syne
``Same Old Lang Syne ''is a song written and sung by Dan Fogelberg released as a single in 1980. It was also included on his 1981 album The Innocent Age. The
song is an autobiographical narrative ballad told in the first person and tells the story of two long - ago romantic interests meeting by chance in a grocery
store on Christmas Eve. The song peaked at # 9 on the Billboard Hot 100 Chart and is now frequently played during the holiday season and alongside traditional
Christmas songs.
</item 37>

<item 38>
Take Me Home, Country Roads
vinyl singles Audio sample file help
</item 38>

<item 39>
I Was Born to Love You (song)
``I Was Born to Love You ''Single by Freddie Mercury from the album Mr. Bad Guy B - side`` Stop All the Fighting'' Released 8 April 1985 Format 7 ''single
Recorded 1984 Musicland Studios, Munich Genre Pop rock, disco Length 3: 37 (7'' and album version) 7: 03 (12 ''extended version) Label CBS Songwriter (s)
Freddie Mercury Producer (s) Freddie Mercury and Reinhold Mack Freddie Mercury singles chronology ``Love Kills'' (1984)`` I Was Born to Love You ''(1985) ``Made
in Heaven'' (1985)`` Love Kills ''(1984) ``I Was Born to Love You'' (1985)`` Made in Heaven ''(1985)
</item 39>

<item 40>
You Left the Water Running
Ten years later, Marsh was mailed a promo copy of "You Left the Water Running" by Redding on Stone Records (the flipside was an instrumental called "The Otis
Jam", which was produced by John Fred, of "Judy in Disguise (with Glasses)" fame). Marsh was fascinated by the song, and mentioned the new single to several
friends, including his attorney, who also happened to represent the Redding estate. He soon found out that Stone Records had not obtained the Redding family's
permission to release the long-lost demo recording, and demanded the single be pulled from circulation.
</item 40>

<item 41>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 41>

<item 42>
End of the Line (Traveling Wilburys song)
``End of the Line ''is the last track from the Traveling Wilburys' first album, Volume 1, released in 1988. It was also issued as the band's second single, in
January 1989. The song's riding - on - the - rails rhythm suggests its theme and the on - the - move nature of the group. It features all the Wilburys
(excluding Bob Dylan, who was on tour at the time) as lead singers; George Harrison, Jeff Lynne and Roy Orbison sing the choruses in turn, while Tom Petty sings
the verses. The song was mainly written by Harrison and was assigned to his publishing company. In keeping with the collaborative concept behind the Wilburys
project, however, all five members received a songwriting credit.
</item 42>

<item 43>
Happiness Is You
Happiness Is You is the 24th album by country singer Johnny Cash, released on Columbia Records in 1966 (see 1966 in music). It contains, among others, "Guess
Things Happen That Way", a re-recording of one of Cash's earliest Sun songs. The record reached No. 10 on the Country charts. The LP was originally to be titled
"That's What You Get For Lovin' Me", taking its title from the Gordon Lightfoot tune included in the album, and promo copies and some early commercial pressings
show this title on the label.
</item 43>

<item 44>
Everything That Glitters (Is Not Gold)
"Everything That Glitters (Is Not Gold)" is a song co-written and recorded by American country music artist Dan Seals. It was released in March 1986 as the
third single from the album "Won't Be Blue Anymore". It peaked at number-one in both the United States and Canada. The song was written by Seals and Bob McDill.
</item 44>

<item 45>
Glad to Be Unhappy
"Glad to Be Unhappy" is a popular song composed by Richard Rodgers, with lyrics by Lorenz Hart. It was introduced in their 1936 musical "On Your Toes" by Doris
Carson and David Morris, although it was not popular at the time, as there was only one 1936 recording of the tune. In the 1937 London production, it was sung
by Gina Malo and Eddie Pola. The song was performed in the 1954 Broadway revival by Kay Coulter and Joshua Shelley.
</item 45>

<item 46>
Arcadia, Tennessee
Arcadia is an unincorporated community located in Sullivan County, Tennessee, just outside Kingsport's eastern city limits. Arcadia, originally known as the
Reedy Creek Settlement, was one of the earliest settlements in present-day Tennessee. Daniel Boone's Wilderness Road ran through this community in 1775. Arcadia
is listed in the National Register of Historical Places which includes the Thomas Fain Plantation. Thomas Fain named his plantation "Arcadia" to which the
surrounding community became known. Arcadia is part of the Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the
Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the Tri-Cities region.
</item 46>

<item 47>
Here I Am (Patty Loveless song)
"Here I Am" is a song written by Tony Arata, and recorded by American country music artist Patty Loveless. It was released in November 1994 as the second single
from her album "When Fallen Angels Fly". The song reached a number 4 peak in February 1995.
</item 47>

<item 48>
Because (Beatles song)
"Because" is a song written by John Lennon (credited to Lennon–McCartney) and recorded by the English rock band the Beatles. It was released on their 1969 album
"Abbey Road", immediately preceding the extended medley on side two of the record. It features a prominent three-part vocal harmony by Lennon, Paul McCartney,
and George Harrison, recorded three times to make nine voices in all.
</item 48>

<item 49>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 49>

<item 50>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 50>

<item 51>
You'll Never Walk Alone
The song is also sung at association football clubs around the world, where it is performed by a massed chorus of supporters on matchday; this tradition began
at Liverpool F.C. after the chart success of the 1963 single of the song by the local Liverpool group Gerry and the Pacemakers.
</item 51>

<item 52>
Sons of the Never Wrong
The Sons of the Never Wrong is a Chicago-based singer/songwriter folk music trio founded in 1992. Current band members are Bruce Roper, Deborah Lader (since
1998), and Sue Demel.
</item 52>

<item 53>
Both Sides, Now
``Both Sides, Now ''is a song by Joni Mitchell, and one of her best - known songs. First recorded by Judy Collins in 1967, Collins' version was a top - ten hit
on the U.S. singles chart during the fall of 1968. It subsequently appeared on Mitchell's 1969 album Clouds. Mitchell re-recorded the song in a lush,
orchestrated fashion for her 2000 album Both Sides Now. In April 2000, Mitchell sang the song with a 70 - piece orchestra at the end of an all - star
celebration for her at the Hammerstein Ballroom in New York City.
</item 53>

<item 54>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 54>

<item 55>
New Kid in Town
``New Kid in Town ''is a song by the Eagles from their 1976 studio album Hotel California. It was written by Don Henley, Glenn Frey and J.D. Souther. Released
as the first single from the album, the song became a number - one hit in the US, and number 20 in the UK. The single version has an earlier fade - out than the
album version. The song features Glenn Frey singing the lead vocals, with Don Henley singing main harmony vocals. Randy Meisner plays the guitarrón mexicano,
Don Felder plays electric guitars, and Joe Walsh plays the electric piano and organ parts. The song won the Grammy Award for Best Vocal Arrangement for Two or
More Voices.
</item 55>

<item 56>
The First Time Ever I Saw Your Face
``The First Time Ever I Saw Your Face ''is a 1957 folk song written by British political singer / songwriter Ewan MacColl for Peggy Seeger, who later became his
wife, to sing. At the time, the couple were lovers, although MacColl was married to someone else. Seeger sang the song when the duo performed in folk clubs
around Britain. During the 1960s, it was recorded by various folk singers and became a major international hit for Roberta Flack in 1972, winning the Grammy
Awards for Record and Song of the Year. Billboard ranked it as the No. 1 song of the year for 1972.
</item 56>

<item 57>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 57>

<item 58>
Where Dead Voices Gather
Where Dead Voices Gather is a book by Nick Tosches. It is, in part, a biography of Emmett Miller, one of the last minstrel singers. Just as importantly, it
depicts Tosches' search for information about Miller, about whom he initially wrote in his book "Country: The Twisted Roots of Rock and Roll". It is also a
study of minstrelsy and its connection to American folk music, country music, the blues and ultimately, rock and roll. In that way, it is a companion volume to
his other books of music journalism, "Country" and "Unsung Heroes of Rock N' Roll".
</item 58>

<item 59>
How Am I Supposed to Live Without You
``How Am I Supposed to Live Without You ''was supposed to be recorded by the duo Air Supply. But when Arista President Clive Davis asked for permission to
change the lyrics of the chorus, Bolton refused, and Davis let go of the song. Subsequently Laura Branigan recorded it as written, and it became the first major
hit for the two songwriters. Bolton's own rendition became a worldwide hit in early 1990.
</item 59>

<item 60>
Back of My Mind
Back of My Mind is the fourth studio album by singer Christopher Cross, released in 1988 through Warner Bros. Records. After both the album and its singles
failed to chart in the United States (although "I Will (Take You Forever)" did chart in several other countries) and due in large part to the general decline in
sales beginning with "Another Page" (1983), Cross was soon released from Warner Bros. "Swept Away" was previously heard on a few episodes of the TV show
"Growing Pains" in 1987. It would be nearly five years until Cross signed a new recording contract with BMG and release a new album, "Rendezvous", in 1993.
</item 60>

<item 61>
Up Where We Belong
``Up Where We Belong ''is a song written by Jack Nitzsche, Buffy Sainte - Marie and Will Jennings that was recorded by Joe Cocker and Jennifer Warnes for the
1982 film An Officer and a Gentleman. It reached record stores in July of that year to coincide with the release of the film. The song is about the belief that
love can withstand the struggles of a relationship and make it stronger.
</item 61>

<item 62>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 62>

<item 63>
Back to the Future (soundtrack)
``The Washington Post ''- Composed by John Philip Sousa`` Mr. Sandman'' - Performed by The Four Aces ``The Ballad of Davy Crockett ''- Performed by Fess
Parker`` Pledging My Love'' - Performed by Johnny Ace ``Out the Window ''- Performed by Edward Van Halen
</item 63>

<item 64>
Take Me Home, Country Roads
vinyl releases (A-side) Single by John Denver and Taffy Nivert from the album Poems, Prayers & Promises Released August 1971 Format 7'' vinyl, 12 ''vinyl, maxi,
CD, digital download, cassette single, DataPlay single Recorded 1971 Genre Country Length 3: 08 Label RCA Records Songwriter (s) Bill Danoff, Taffy Nivert, John
Denver Producer (s) Milton Okun, Susan Ruskin John Denver and Taffy Nivert singles chronology`` Friends With You'' (1971) ``Take Me Home, Country Roads
''(1971)`` Everyday'' (1972) ``Friends With You ''(1971)`` Take Me Home, Country Roads'' (1971) ``Everyday ''(1972) Olivia Newton - John singles chronology``
What Is Life'' (1972) What Is Life 1972 ``Take Me Home, Country Roads ''(1973) Take Me Home, Country Roads1973`` Let Me Be There'' (1973) Let Me Be There 1973 B
- side B - side of one of earliest U.S.
</item 64>

<item 65>
Red Red Wine
``Red Red Wine ''is a song originally written, performed, and recorded by American singer Neil Diamond in 1967. It is included on Neil's second studio album,
Just for You. The lyrics are sung from the perspective of a person who finds that drinking red wine is the only way to forget his woes.
</item 65>

<item 66>
Let There Be Love (1953 Joni James album)
Let There Be Love is Joni James debut album, recorded in 1953 and released by MGM Records at the end of the year. It was released in a four-disc 10-inch 78-rpm
record box, in both a two-disc 7-inch 45-rpm extended-play foldout album and a four-disc 45-rpm regular-play box and on a 10-inch 33⅓-rpm album. The serial
number, 222, coincidentally included James's lucky number, "22," which appeared in many of her record serial numbers all over the world.br
</item 66>

<item 67>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 67>

<item 68>
Claridon, Marion County, Ohio
Claridon is an unincorporated community in Marion County, Ohio, United States. Claridon is located on Ohio State Route 95, east of Marion, between Marion and
Mt. Gilead. The community is served by River Valley Local School District.
</item 68>

<item 69>
The Devil Went Down to Georgia
The song is written in the key of D minor. Vassar Clements originally wrote the basic melody an octave lower, in a tune called ``Lonesome Fiddle Blues
''released on Clements' self - titled 1975 album on which Charlie Daniels played guitar. The Charlie Daniels Band moved it up an octave and put words to it. The
song's verses are closer to being spoken rather than sung (i.e., recitation), and tell the story of a boy named Johnny, in a variant on the classic deal with
the Devil. The performances of Satan and Johnny are played as instrumental bridges. The song was the band's biggest hit, reaching number three on the Billboard
Hot 100. It is featured in the 1980 film Urban Cowboy, whose choreographer, Patsy Swayze, claims that she set the song's tempo.`` How fast can you dance it?''
Daniels asked. ``How fast can you play it? ''Swayze replied, but considering that the song was recorded in December 1978 and Urban Cowboy was filmed in 1979, it
would have been impossible for Swayze to set the recorded song's tempo.
</item 69>

<item 70>
Let the Jukebox Keep On Playing
"Let the Jukebox Keep On Playing" is a 1955 country song written by Carl Perkins. It was released on October 22, 1955 by Sun Records as a 78 and 45 single, 224,
b/w "Gone, Gone, Gone". The song was a follow-up to "Turn Around", released on Flip.
</item 70>

<item 71>
Larry Richardson
Larry Richardson (August 9, 1927- June 17, 2007) was an American bluegrass and old time banjoist and guitarist from Galax, Virginia. He is known for his work
with the Lonesome Pine Fiddlers, Bill Monroe and His Bluegrass Boys, and the Blue Ridge Boys.
</item 71>

<item 72>
The Needle and the Damage Done
``The Needle and the Damage Done ''is a song by Neil Young that describes the destruction caused by the heroin addiction of musicians he knew. Though not
specifically about him, the song was inspired by the heroin addiction of his friend and Crazy Horse bandmate Danny Whitten. It previews the theme of the
Tonight's the Night album that reflects Young's grief over the heroin overdose and death of both Whitten and Bruce Berry, a roadie for Young and Crazy Horse.
</item 72>

<item 73>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 73>

<item 74>
My Baby's Got Good Timing
"My Baby's Got Good Timing" is a song co-written and recorded by American country music artist Dan Seals. It was released in October 1984 as the second single
from his album "San Antone". It peaked at #2, thus becoming his first top 5 hit. The song was written by Seals and Bob McDill.
</item 74>

<item 75>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 75>

<item 76>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 76>

<item 77>
Never Gonna Fall in Love Again
"Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's
self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song
reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
</item 77>

<item 78>
Hampton Falls, New Hampshire
Hampton Falls (formerly the Third Parish and Hampton falls) is a New England town in Rockingham County, New Hampshire, United States. The population was 2,236
at the 2010 census.
</item 78>

<item 79>
Feelin' the Same Way
"Feelin' the Same Way" is a name of a song by Norah Jones released on her debut album "Come Away with Me". It was written by the songwriter Lee Alexander. The
song charted at number 72 on the UK Singles Chart, but it was not as successful as its successor, "Come Away with Me". The song was the second single released
from "Come Away with Me".
</item 79>

<item 80>
Falling Waters, West Virginia
Falling Waters is a census-designated place (CDP) on the Potomac River in Berkeley County, West Virginia. It is located along Williamsport Pike (US 11) north of
Martinsburg. According to the 2010 census, Falling Waters has a population of 876. An 1887 "Scientific American" article claimed that the first U.S. railroad
was built in Falling Waters in 1814.
</item 80>

<item 81>
Jason Deere
Jason Todd Deere (born December 19, 1968 in Enid, Oklahoma) is an American singer, songwriter and record producer. He has written memorable songs for acts like
Lady Antebellum, Little Big Town, LeAnn Rimes, Jessica Simpson, Jim Brickman, SHeDAISY, Be Be Winans, Natalie Grant, Point of Grace, Wanessa Camargo, Leonardo,
Luiza Possi, The Wreckers and he has a lengthy list of film, television and production credits.
</item 81>

<item 82>
Comfortably Numb
After leaving Pink Floyd, Waters first performed ``Comfortably Numb ''at the 1990 concert staging of The Wall -- Live in Berlin on 21 July 1990. The event's
purpose was to commemorate the fall of the Berlin Wall. Roger Waters sang lead, Van Morrison sang Gilmour's vocal parts backed by Rick Danko and Levon Helm of
The Band, with guitar solos by Rick Di Fonzo and Snowy White, and backup by the Rundfunk Orchestra & Choir. This version was used in the Academy Award - winning
2006 film The Departed, directed by Martin Scorsese. It is also heard in the TV show episode of The Sopranos, titled`` Kennedy and Heidi'', when Christopher
Moltisanti plays The Departed soundtrack on his car stereo before a serious accident. Van Morrison's 2007 compilation album, Van Morrison at the Movies --
Soundtrack Hits includes this version.
</item 82>

<item 83>
Just Don't Want to Be Lonely
``Just Do n't Want to Be Lonely ''is a song written by Bobby Eli, John Freeman and Vinnie Barrett, originally recorded in 1973 by Ronnie Dyson and popularized
internationally by The Main Ingredient. Dyson's version reached No. 60 in the US Pop chart, No. 30 Adult Contemporary, and No. 29 in the US R&B chart. Its
flipside was`` Point of No Return,'' a song written by Tom Bell & Linda Creed.
</item 83>

<item 84>
I'll Go Crazy (Andy Griggs song)
"I'll Go Crazy" is a song co-written and recorded by American country music artist Andy Griggs. It was released in July 1999 as the second single from the album
"You Won't Ever Be Lonely". The song reached number 10 on the "Billboard" Hot Country Singles & Tracks chart. Griggs wrote this song with Zack Turner and Lonnie
Wilson.
</item 84>

<item 85>
Picture (song)
``Picture ''is a duet written by American music artists Kid Rock and Sheryl Crow, released on November 12, 2002 as the fourth single and ninth track from Kid
Rock's 2001 album Cocky. The original recording on the album is performed by Kid Rock and Sheryl Crow. Rock re-recorded the song for the radio with alternative
country singer Allison Moorer because Atlantic was initially unable to get the rights from Crow's label to release the album version as a single. When the
Moorer version was released, some radio stations began playing the Crow version instead, leading Billboard to credit the song variously to Kid Rock featuring
Sheryl Crow or Allison Moorer. The song was a commercial and critical success and was nominated for Vocal Event of The Year at the 2003 Country Music
Association awards.
</item 85>

<item 86>
The Devil Went Down to Georgia
``The Devil Went Down to Georgia ''Single by Charlie Daniels from the album Million Mile Reflections B - side`` Rainbow Ride'' Released May 21, 1979 Genre
Bluegrass, country, country rock Length 3: 34 Label Epic Songwriter (s) Charlie Daniels Tom Crain ``Taz ''DiGregorio Fred Edwards Charles Hayward James W.
Marshall Producer (s) John Boylan Charlie Daniels singles chronology`` Trudy'' (1978) ``The Devil Went Down to Georgia ''(1979)`` Mississippi'' (1979) ``Trudy
''(1978)`` The Devil Went Down to Georgia'' (1979) ``Mississippi ''(1979)
</item 86>

<item 87>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 87>

<item 88>
L.A. Guns
L.A. Guns are an American hard rock band from Los Angeles, California, formed in 1983. As of 2017, the lineup consists of Phil Lewis (lead vocals, rhythm
guitar), Tracii Guns (guitar), Michael Grant (guitar), Johnny Martin (bass, backing vocals) and Shane Fitzgibbon (drums). The first incarnation of the group was
formed by Tracii Guns in 1983 and merged with fellow Los Angeles group Hollywood Rose to form Guns N 'Roses in 1984. In 1985, the group was reformed by Guns and
singer Paul Black adding Mick Cripps and Nickey Alexander. Black would soon be replaced by former Girl singer Phil Lewis while former Faster Pussycat bassist
Kelly Nickels was added to the group. Later, Alexander would be replaced by former W.A.S.P. drummer Steve Riley with this being known as the ``classic lineup
''of L.A. Guns. They achieved moderate chart success in the late 1980s and early 1990s. However, the group went through numerous lineup changes (with Riley
being the most consistent member) and failed to regain mainstream attention.
</item 88>

<item 89>
When I Could Come Home to You
"When I Could Come Home to You" is a song co-written and recorded by American country music artist Steve Wariner. It was released in October 1989 as the third
single from the album "I Got Dreams". The song reached #5 on the "Billboard" Hot Country Singles chart. Wariner wrote the song with Roger Murrah.
</item 89>

<item 90>
Just Got Started Lovin' You
"Just Got Started Lovin' You" is a song co-written and recorded by American country music artist James Otto. It was released in July 2007 as the first single
from his album "Sunset Man". On the Hot Country Songs chart dated for May 17, 2008, the song has also become Otto's first (and to date, his only) number-one
hit. The song was also the number one song on Billboard's year-end 2008 Hot Country Songs chart.
</item 90>

<item 91>
Marni Nixon
In 1956, she worked closely with Deborah Kerr to supply the star's singing voice for the film version of Rodgers and Hammerstein's The King and I and the next
year she again worked with Kerr to dub her voice in An Affair to Remember. That year, she also sang for Sophia Loren in Boy on a Dolphin. In 1960, she dubbed
Janet Leigh's voice in Pepe and had an on - screen chorus role in Can - Can. In 1961's West Side Story, the studio kept her work on the film (as the singing
voice of Natalie Wood's Maria) a secret from the actress, and Nixon also dubbed Rita Moreno's singing in the film's ``Tonight ''quintet. She asked the film's
producers for, but did not receive, any direct royalties from her work on the film, but Leonard Bernstein contractually gave her 1 / 4 of one percent of his
personal royalties from it. In 1962, she also sang Wood's high notes in Gypsy.
</item 91>

<item 92>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 92>

<item 93>
Under Your Spell Again
"Under Your Spell Again" is a song co-written and recorded by American country music artist Buck Owens. The song peaked at number 4 on the U.S. "Billboard" Hot
Country Singles chart.
</item 93>

<item 94>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 94>

<item 95>
Heaven Help the Child
Heaven Help the Child is the 1973 album by country singer-songwriter Mickey Newbury. The album was Newbury's third consecutive release recorded at Cinderella
Studios. Noted for its dramatic remakes of four previous Newbury songs: "Sweet Memories", "Good Morning Dear" from "Harlequin Melodies", "Sunshine" from "Sings
His Own" and "San Francisco Mabel Joy" from "Looks Like Rain", the album is considered equal among Newbury's acclaimed "Looks Like Rain" and "Frisco Mabel Joy".
Apart from its definitive versions of three of Newbury's early songwriting hits, the album is also acclaimed for its title track, with its multi-generational
narrative, the haunting "Cortelia Clark," and the bluegrass classic "Why You Been Gone So Long." In his AllMusic review of the LP, Thom Jurek declares,
"Newbury, for the third time in as many recording sessions, came up with a record that defies categorization. And for the third time in a row, he had done the
impossible, created a masterpiece, a work of perfection."
</item 95>

<item 96>
By the Light of the Silvery Moon (song)
``By The Light of the Silvery Moon ''or`` By the Light of the Silv'ry Moon'' is a popular song. The music was written by Gus Edwards, and the lyrics by Edward
Madden. The song was published in 1909 and first performed on stage by Lillian Lorraine in the Ziegfeld Follies of 1909. It was one of a series of moon -
related Tin Pan Alley songs of the era. The song was also used in the short - lived Broadway show Miss Innocence (September 27 - October 9, 1909) when it was
sung by Frances Farr.
</item 96>

<item 97>
Since You Been Gone
Rainbow's cover version, released in 1979 with Graham Bonnet on lead vocals, was a Top 10 single in the United Kingdom and was named the 82nd best hard rock
song of all time by VH1. Rainbow's version was used in a 2009 T - Mobile advertisement filmed at Liverpool Street station in London, England.
</item 97>

<item 98>
Take Me Home, Country Roads
``Take Me Home, Country Roads ''One of earliest U.S.
</item 98>

<item 99>
Crockett County
Crockett County is the name of two counties in the United States, both named for frontiersman and politician Davy Crockett:
</item 99>

<item 100>
Live and Beyond
Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on
bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain"
written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
</item 100>
=== END ITEM id=7bea580ca014f656 ===
