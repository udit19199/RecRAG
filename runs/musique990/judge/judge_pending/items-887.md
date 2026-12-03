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

=== ITEM id=50317843d5d41038 ===
Gold sentences and facts:
Sentence 0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States. The population was 871 at the 2010 census.
  Fact 0.0: Cleveland is a town in the Cleveland Township of Rowan County, North Carolina, United States.
  Fact 0.1: The population of Cleveland was 871 at the 2010 census.
Sentence 1: ``All by Myself ''is a song by American artist Eric Carmen released in 1975. The verse is based on the second movement (Adagio sostenuto) of Sergei Rachmaninoff's Piano Concerto No. 2 in C minor, Opus 18. The chorus is borrowed from the song`` Let's Pretend'', which Carmen wrote and recorded with the Raspberries in 1972.
  Fact 1.0: 'All by Myself' is a song by American artist Eric Carmen.
  Fact 1.1: 'All by Myself' was released in 1975.
  Fact 1.2: The verse of 'All by Myself' is based on the second movement (Adagio sostenuto) of Sergei Rachmaninoff's Piano Concerto No. 2 in C minor, Opus 18.
  Fact 1.3: The chorus of 'All by Myself' is borrowed from the song 'Let's Pretend'.
  Fact 1.4: Eric Carmen wrote and recorded 'Let's Pretend' with the Raspberries in 1972.
Sentence 2: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
  Fact 2.0: Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina.
  Fact 2.1: Gold Hill is near the Cabarrus County line.
  Fact 2.2: Gold Hill is situated near the Yadkin River.
  Fact 2.3: Gold Hill is served by U.S. Highway 52.
  Fact 2.4: Gold Hill is served by Old Beatty Ford Road.
  Fact 2.5: Gold was found in Gold Hill, a small town outside Salisbury, in the 19th century.
Sentence 3: The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
  Fact 3.0: The Definitive Collection is a 1997 greatest hits compilation album.
  Fact 3.1: The Definitive Collection is a compilation of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen.
  Fact 3.2: The Definitive Collection features five hits by the Raspberries.
  Fact 3.3: The Raspberries are a power pop group which Eric Carmen led in the early 1970s.
  Fact 3.4: The Definitive Collection contains Eric Carmen's versions of two major hits he wrote for Shaun Cassidy.
  Fact 3.5: The Definitive Collection contains two popular songs from the movie 'Dirty Dancing'.
  Fact 3.6: The Definitive Collection contains Eric Carmen's greatest hit, 'All By Myself'.

Retrieved items:
<item 1>
I Cross My Heart
``I Cross My Heart ''Single by George Strait from the album Pure Country B - side`` You're Right, I'm Wrong'' Released September 28, 1992 Recorded April 16,
1992 Genre Country Length 3: 30 Label MCA Nashville 54478 Songwriter (s) Steve Dorff, Eric Kaz Producer (s) Tony Brown George Strait singles chronology ``So
Much Like My Dad ''(1992)`` I Cross My Heart'' (1992) ``Heartland ''(1993)`` So Much Like My Dad'' (1992) ``I Cross My Heart ''(1992)`` Heartland'' (1993)
</item 1>

<item 2>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 2>

<item 3>
Lovin' All Night
"Lovin' All Night" is a song written and performed by American country music artist Rodney Crowell. It was released in March 1992 as the first single from his
album "Life Is Messy". The song peaked at number 10 on the Billboard Hot Country Singles and Tracks chart.
</item 3>

<item 4>
Crockett County
Crockett County is the name of two counties in the United States, both named for frontiersman and politician Davy Crockett:
</item 4>

<item 5>
I'm Not Lisa
``I'm Not Lisa ''is a country music song written and recorded by American country artist Jessi Colter. It was released as a single on January 16, 1975, by
Capitol Records.`` I'm Not Lisa'' would become Colter's first major hit as a solo artist.
</item 5>

<item 6>
Heart Like Mine
"Heart Like Mine" is a song co-written and recorded by American country music artist Miranda Lambert. It was released in January 2011 as the fifth and final
single from her 2009 album "Revolution". Lambert co-wrote this song with Ashley Monroe and Travis Howard.
</item 6>

<item 7>
Give My Love to Rose
Give My Love to Rose is a country song by Johnny Cash, which he recorded together with the Tennessee Two at Sun Records under the production of Sam Phillips in
1957. The song was released in August of the same year as the B - side of the single ``Home of the Blues ''(Sun 279), which reached No. 3 in the Country Jockey
charts and No. 5 in the Country & Western Chart.`` Give My Love To Rose'' reached No. 13 in the Country & Western Chart.
</item 7>

<item 8>
All by Myself
``All by Myself ''is a song by American artist Eric Carmen released in 1975. The verse is based on the second movement (Adagio sostenuto) of Sergei
Rachmaninoff's Piano Concerto No. 2 in C minor, Opus 18. The chorus is borrowed from the song`` Let's Pretend'', which Carmen wrote and recorded with the
Raspberries in 1972.
</item 8>

<item 9>
Unmistakably Lou
Unmistakably Lou is an album by American R&B singer Lou Rawls, released in 1977 on the Philadelphia International Records label. It was Rawls' second PIR album
and performed respectably (#14 R&B and #41 pop), although its sales fell well short of his 1976 PIR debut "All Things in Time". Only one single, "See You When I
Git There", was released from the album in the US; alongside "You'll Never Find Another Love Like Mine" and "Lady Love", it remains one of Rawls' best-known PIR
songs. Like its predecessor, "Unmistakably Lou" is a well-regarded album for its mix of high-quality Philadelphia soul songs and other more jazz-influenced
tracks (atypical and distinctive for a PIR production). Rawls won the Grammy Award for Best Male R&B Vocal Performance for the album in 1978.
</item 9>

<item 10>
Same Old Lang Syne
``Same Old Lang Syne ''is a song written and sung by Dan Fogelberg released as a single in 1980. It was also included on his 1981 album The Innocent Age. The
song is an autobiographical narrative ballad told in the first person and tells the story of two long - ago romantic interests meeting by chance in a grocery
store on Christmas Eve. The song peaked at # 9 on the Billboard Hot 100 Chart and is now frequently played during the holiday season and alongside traditional
Christmas songs.
</item 10>

<item 11>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 11>

<item 12>
Troy Independent School District
Located in Bell County, the district extends into a small portion of Falls County. In addition to Troy, the district also serves the unincorporated communities
of Pendleton, Belfalls, and Oenaville.
</item 12>

<item 13>
Silly Sally
"Silly Sally" is a song by Iron Butterfly that was released as a single in 1971 after the departure of Doug Ingle. Mike Pinera and M. Jones wrote "Silly Sally"
in an attempt to keep the band together. Though the usual B-side is "Stone Believer", it has also been issued with "Butterfly Bleu" (voice box solo) on the
B-side. The single did not chart and in 1971 Iron Butterfly disbanded.
</item 13>

<item 14>
Finley, Washington
Finley is a census-designated place (CDP) in Benton County, Washington, United States. The population was 6,012 at the 2010 census. It is located to the
southeast of the larger city of Kennewick.
</item 14>

<item 15>
1100 Bel Air Place
1100 Bel Air Place is an album of love songs performed by Julio Iglesias, and released by Columbia Records in 1984. It was the first of Iglesias' albums to be
performed largely in English, and it is generally considered his breakthrough album in English speaking markets.
</item 15>

<item 16>
Take Me Home, Country Roads
vinyl singles Audio sample file help
</item 16>

<item 17>
I Sang Dixie
"I Sang Dixie" is a song written and recorded by American country music artist Dwight Yoakam. It was released in October 1988 as the second single from his
album "Buenas Noches from a Lonely Room". In 1989, "I Sang Dixie" went to number one on the US Country chart.
</item 17>

<item 18>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 18>

<item 19>
Richland County, South Carolina
As of the 2010 United States Census, there were 384,504 people, 145,194 households, and 89,357 families residing in the county. The population density was 507.9
inhabitants per square mile (196.1/km2). There were 161,725 housing units at an average density of 213.6 per square mile (82.5/km2). The racial makeup of the
county was 47.3% white, 45.9% black or African American, 2.2% Asian, 0.3% American Indian, 0.1% Pacific islander, 1.9% from other races, and 2.2% from two or
more races. Those of Hispanic or Latino origin made up 4.8% of the population.
</item 19>

<item 20>
What's in Our Heart
What's in Our Heart is an album by American country music artists George Jones and Melba Montgomery released in 1963 on United Artists Records.
</item 20>

<item 21>
Mississippi Joe Callicott
Callicott was born in Nesbit, Mississippi, United States. In 1929 he played second guitar in Garfield Akers' duet recording, "Cottonfield Blues". His "Love Me
Baby Blues" has been covered by various artists, e.g. (under the title of "France Chance") by Ry Cooder. Arhoolie Records recorded Callicott commercially in the
mid-1960s. Some of his 1967 recordings (recorded by the music historian, George Mitchell) were re-released in 2003, on the Fat Possum record label. His best
known recordings are "Great Long Ways From Home" and "Hoist Your Window and Let Your Curtain Down". Callicott also recorded, as noted by one music journalist,
"his lilting "Fare Thee Well Blues.""
</item 21>

<item 22>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 22>

<item 23>
Batson, Texas
Batson is an unincorporated community located on State Highway 105 in southwestern Hardin County, Texas, United States. It is part of the Beaumont–Port Arthur
Metropolitan Statistical Area.
</item 23>

<item 24>
End of the Line (Traveling Wilburys song)
``End of the Line ''is the last track from the Traveling Wilburys' first album, Volume 1, released in 1988. It was also issued as the band's second single, in
January 1989. The song's riding - on - the - rails rhythm suggests its theme and the on - the - move nature of the group. It features all the Wilburys
(excluding Bob Dylan, who was on tour at the time) as lead singers; George Harrison, Jeff Lynne and Roy Orbison sing the choruses in turn, while Tom Petty sings
the verses. The song was mainly written by Harrison and was assigned to his publishing company. In keeping with the collaborative concept behind the Wilburys
project, however, all five members received a songwriting credit.
</item 24>

<item 25>
Just Don't Want to Be Lonely
``Just Do n't Want to Be Lonely ''is a song written by Bobby Eli, John Freeman and Vinnie Barrett, originally recorded in 1973 by Ronnie Dyson and popularized
internationally by The Main Ingredient. Dyson's version reached No. 60 in the US Pop chart, No. 30 Adult Contemporary, and No. 29 in the US R&B chart. Its
flipside was`` Point of No Return,'' a song written by Tom Bell & Linda Creed.
</item 25>

<item 26>
I Belong to Me
"I Belong to Me" is a song by American recording artist Jessica Simpson from her fifth studio album, "A Public Affair". The song was written by Diane Warren and
produced by Stargate. It was released on September 26, 2006 by Epic Records, as the second single from the album. Originally the song was not included in the
standard version of the album, but was released in a version of Walmart as a bonus track. The lyrics of "I Belong to Me" is constructed in verse-chorus format
and focuses on the dissatisfaction of love.
</item 26>

<item 27>
Terry Nelson (musician)
Terry Nelson Skinner (born August 24, 1947) was an American disc jockey from Russellville, Alabama, United States. Together with a group of studio musicians,
Nelson released a single in 1971 under the name C. Company featuring Terry Nelson. The single, entitled "Battle Hymn of Lt. Calley", was a spoken-word recording
with a musical background which defended William Calley and the incident at My Lai, for which Calley was court-martialed in 1970-71. Originally issued on a
small local label, Quickit Records, it was reissued nationally on Plantation Records in April 1971. The single reached No. 37 on the "Billboard" Hot 100 charts
and No. 49 on Hot Country Songs.
</item 27>

<item 28>
Allen, Arizona
Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post
office closed and the town has been abandoned since.
</item 28>

<item 29>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 29>

<item 30>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 30>

<item 31>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 31>

<item 32>
Richland County, South Carolina
Those of Hispanic or Latino origin made up 4.8% of the population. In terms of ancestry, 9.6% were German, 8.6% were English, 7.6% were Irish, and 7.1% were
American.Of the 145,194 households, 32.9% had children under the age of 18 living with them, 39.6% were married couples living together, 17.7% had a female
householder with no husband present, 38.5% were non-families, and 30.2% of all households were made up of individuals. The average household size was 2.43 and
the average family size was 3.05. The median age was 32.6 years.The median income for a household in the county was $47,922 and the median income for a family
was $61,622. Males had a median income of $42,453 versus $34,012 for females. The per capita income for the county was $25,805.
</item 32>

<item 33>
Followin' a Feelin'
Followin' a Feelin' is the third studio album by Australian country music artist Sherrié Austin. It was released in 2001 by WE Records and peaked at No. 43 on
the "Billboard" Top Country Albums chart. The album's only charted single was a cover of Dolly Parton's "Jolene". Austin's version of the song reached No. 55 on
the Hot Country Songs charts in July 2001.
</item 33>

<item 34>
Bowie Independent School District
The Bowie Independent School District is a public school district based in Bowie, Texas (USA). Located in Montague County, the district also serves the city of
Sunset. Small portions of the district extend into Jack and Clay counties.
</item 34>

<item 35>
Home Alone Tonight
``Home Alone Tonight ''is a song recorded by American country music artist Luke Bryan as a duet with Karen Fairchild of American country music group Little Big
Town for his fifth studio album, Kill the Lights (2015). Upon the release of the album, the song entered the Billboard Hot Country Songs chart at number 33 on
the strength of digital downloads. It was serviced to American country radio on November 23, 2015 as the album's third official single.
</item 35>

<item 36>
Take Me Home, Country Roads
``Take Me Home, Country Roads ''One of earliest U.S.
</item 36>

<item 37>
That's All Right
Elvis Presley's version was recorded in July 1954. Its catalogue number was Sun 209. The label reads ``That's All Right ''(omitting`` Mama'' from the original
title), and names the performers as Elvis Presley, Scotty and Bill. Arthur Crudup was credited as the composer on the label of Presley's single, but even after
legal battles into the 1970s, was reportedly never paid royalties. An out - of - court settlement was supposed to pay Crudup an estimated $60,000 in back
royalties, but never materialized. Crudup had used lines in his song that had been present in earlier blues recordings, including Blind Lemon Jefferson's 1926
song ``That Black Snake Moan ''.
</item 37>

<item 38>
'Til I Gain Control Again
``'Til I Gain Control Again ''is a country song written by Rodney Crowell and originally recorded by Emmylou Harris in 1975. The song was included on her 1975
studio album Elite Hotel and was performed by Alison Krauss in 2016 as part of a tribute album to Harris titled: The Life & Songs of Emmylou Harris. The song
was covered by Willie Nelson on his`` Greatest Hits (& Some That Will Be)'', a compilation album by country artist Willie Nelson released in 1981 as a double -
LP. The song was later covered by Crystal Gayle in 1982 and Blue Rodeo in 1993. Crowell recorded his own version of the song on his 1981 self - titled album. It
was also covered by Van Morrison on his Pay the Devil Album out in 2006. The gothic band This Mortal Coil covered this song on their album Blood released on
April 22, 1991.
</item 38>

<item 39>
Aretha Franklin
After turning 18, Franklin confided to her father that she aspired to follow Sam Cooke to record pop music. Serving as her manager, C.L. agreed to the move and
helped to produce a two - song demo that soon was brought to the attention of Columbia Records, who agreed to sign her in 1960. Franklin was signed as a ``five
- percent artist ''. During this period, Franklin would be coached by choreographer Cholly Atkins to prepare for her pop performances. Before signing with
Columbia, Sam Cooke tried to persuade Franklin's father to have his label, RCA sign Franklin. He had also been courted by local record label owner Berry Gordy
to sign Franklin and her elder sister Erma to his Tamla label. Franklin's father felt the label was not established enough yet. Franklin's first Columbia
single,`` Today I Sing the Blues'', was issued in September 1960 and later reached the top ten of the Hot Rhythm & Blues Sellers chart.
</item 39>

<item 40>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 40>

<item 41>
How Am I Supposed to Live Without You
``How Am I Supposed to Live Without You ''was supposed to be recorded by the duo Air Supply. But when Arista President Clive Davis asked for permission to
change the lyrics of the chorus, Bolton refused, and Davis let go of the song. Subsequently Laura Branigan recorded it as written, and it became the first major
hit for the two songwriters. Bolton's own rendition became a worldwide hit in early 1990.
</item 41>

<item 42>
Big Girls Don't Cry (Lynn Anderson song)
"Big Girls Don't Cry" is a single by American country music artist Lynn Anderson. Released in July 1968, it was the first single from her album "Big Girls Don't
Cry". The song peaked at number 12 on the "Billboard" Hot Country Singles chart. It also reached number 1 on the "RPM" Country Tracks chart in Canada.
</item 42>

<item 43>
Happiness Is You
Happiness Is You is the 24th album by country singer Johnny Cash, released on Columbia Records in 1966 (see 1966 in music). It contains, among others, "Guess
Things Happen That Way", a re-recording of one of Cash's earliest Sun songs. The record reached No. 10 on the Country charts. The LP was originally to be titled
"That's What You Get For Lovin' Me", taking its title from the Gordon Lightfoot tune included in the album, and promo copies and some early commercial pressings
show this title on the label.
</item 43>

<item 44>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 44>

<item 45>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 45>

<item 46>
Motley County Independent School District
Motley County Independent School District is a public school district based in Matador, Texas (USA). The district serves all of Motley County with the exception
of a small portion in the north, which is served by the Turkey-Quitaque Independent School District. A small portion of northeastern Floyd County lies within
the district.
</item 46>

<item 47>
Here I Am (Patty Loveless song)
"Here I Am" is a song written by Tony Arata, and recorded by American country music artist Patty Loveless. It was released in November 1994 as the second single
from her album "When Fallen Angels Fly". The song reached a number 4 peak in February 1995.
</item 47>

<item 48>
Ohio (Crosby, Stills, Nash & Young song)
``Ohio ''is a protest song and counterculture anthem written and composed by Neil Young in reaction to the Kent State shootings of May 4, 1970, and performed by
Crosby, Stills, Nash & Young. It was released as a single, backed with Stephen Stills's`` Find the Cost of Freedom'', peaking at number 14 on the US Billboard
Hot 100 and number 16 in Canada. Although a live version of ``Ohio ''was included on the group's 1971 double album Four Way Street, the studio versions of both
songs did not appear on an LP until the group's compilation So Far was released in 1974. The song also appeared on the Neil Young compilation albums Decade,
released in 1977, and Greatest Hits, released in 2004.
</item 48>

<item 49>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 49>

<item 50>
Al Bell
Al Bell (born Alvertis Isbell, March 15, 1940) is an American record producer, songwriter, and record executive. He is best known as having been an executive
and co-owner of Stax Records, based in Memphis, Tennessee, during the latter half of the label's 19-year existence.
</item 50>
=== END ITEM id=50317843d5d41038 ===

=== ITEM id=178ea0a12e293366 ===
Gold sentences and facts:
Sentence 0: During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However, competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most notable holdouts.
  Fact 0.0: During the NES era, Nintendo maintained exclusive control over titles released for the system.
  Fact 0.1: Nintendo had to approve every game released for the NES.
  Fact 0.2: Each third-party developer could only release up to five games per year for the NES.
  Fact 0.3: Some third parties got around the five-games-per-year limit by using different names.
  Fact 0.4: Konami used the 'Ultra Games' brand to get around the five-games-per-year limit.
  Fact 0.5: Games released for the NES could not be released on another console within two years.
  Fact 0.6: Nintendo was the exclusive manufacturer and supplier of NES cartridges.
  Fact 0.7: Competition from Sega's console brought an end to this practice.
  Fact 0.8: In 1991, Acclaim began releasing games for both Nintendo's and Sega's platforms.
  Fact 0.9: Most of Nintendo's other licensees followed Acclaim over the next several years.
  Fact 0.10: Capcom licensed some games to Sega instead of producing them directly.
  Fact 0.11: Capcom and Square were the most notable holdouts from releasing games for both platforms.
Sentence 1: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 1.0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console.
  Fact 1.1: The Nintendo Entertainment System was developed and manufactured by Nintendo.
  Fact 1.2: The Nintendo Entertainment System was initially released in Japan as the Family Computer on July 15, 1983.
  Fact 1.3: The Family Computer's Japanese name is ファミリーコンピュータ (Hepburn: Famirī Konpyūta).
  Fact 1.4: The Family Computer is also known by the portmanteau abbreviation Famicom (ファミコン, Famikon).
  Fact 1.5: The Family Computer is abbreviated as FC.
  Fact 1.6: The Nintendo Entertainment System was released in North America during 1985.
  Fact 1.7: The Nintendo Entertainment System was released in Europe during 1986.
  Fact 1.8: The Nintendo Entertainment System was released in Australia in 1987.
  Fact 1.9: In South Korea, the Nintendo Entertainment System was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi).
  Fact 1.10: In South Korea, the Hyundai Comboy was distributed by SK Hynix.
  Fact 1.11: SK Hynix was known as Hyundai Electronics at that time.
  Fact 1.12: The Nintendo Entertainment System was succeeded by the Super Nintendo Entertainment System.
Sentence 2: Robodemons is an action video game with shooting elements that was released for the Nintendo Entertainment System by Color Dreams on December 20, 1989. Like all Color Dreams games, Robodemons was not officially licensed by Nintendo.
  Fact 2.0: Robodemons is an action video game with shooting elements.
  Fact 2.1: Robodemons was released for the Nintendo Entertainment System by Color Dreams on December 20, 1989.
  Fact 2.2: Like all Color Dreams games, Robodemons was not officially licensed by Nintendo.

Retrieved items:
<item 1>
Nintendo Entertainment System
Nintendo's near monopoly on the home video game market left it with a degree of influence over the industry. Unlike Atari, which never actively courted
third-party developers (and even went to court in an attempt to force Activision to cease production of Atari 2600 games), Nintendo had anticipated and
encouraged the involvement of third-party software developers; strictly, however, on Nintendo's terms. Some of the Nintendo platform-control measures were
adopted by later console manufacturers such as Sega, Sony, and Microsoft, although not as stringent.
</item 1>

<item 2>
Philips CD-i
Philips at first marketed CD-i as a family entertainment product, and avoided mentioning video games to not compete against game consoles. Early software
releases focused heavily on educational, music, and self-improvement titles, with only a few games, many of them adaptations of board games such as Connect
Four. However, the system was handily beaten in the market for multimedia devices by cheap low-end PCs, and the games were the best-selling software. By 1993
Philips encouraged MS-DOS and console developers to create games, introduced a $250 peripheral with more memory and support for full-motion video, and added to
new consoles a second controller port for multiplayer games.The attempts to develop a foothold in the games market were unsuccessful, as the system was designed
strictly as a multimedia player and thus was under-powered compared to other gaming platforms on the market in most respects. Earlier CD-i games included
entries in popular Nintendo franchises, although those games were not developed by Nintendo. Specifically, a Mario game (titled Hotel Mario), and three Legend
of Zelda games were released: Zelda: The Wand of Gamelon, Link: The Faces of Evil and Zelda's Adventure.
</item 2>

<item 3>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 3>

<item 4>
Super Nintendo Entertainment System
The rivalry between Nintendo and Sega resulted in what has been described as one of the most notable console wars in video game history, in which Sega
positioned the Genesis as the "cool" console, with more mature titles aimed at older gamers, and edgy advertisements that occasionally attacked the competition.
Nintendo however, scored an early public relations advantage by securing the first console conversion of Capcom's arcade classic Street Fighter II for SNES,
which took over a year to make the transition to Genesis. Despite the Genesis's head start, much larger library of games, and lower price point, the Genesis
only represented an estimated 60% of the American 16-bit console market in June 1992, and neither console could maintain a definitive lead for several years.
Donkey Kong Country is said to have helped establish the SNES's market prominence in the latter years of the 16-bit generation, and for a time, maintain against
the PlayStation and Saturn. According to Nintendo, the company had sold more than 20 million SNES units in the U.S. According to a 2014 Wedbush Securities
report based on NPD sales data, the SNES ultimately outsold the Genesis in the U.S. market.
</item 4>

<item 5>
Dragon Knight 4
Dragon Knight 4 (ドラゴンナイト４) is an erotic role-playing video game developed by ELF Corporation and released only in Japan for several platforms between 1994 and
1997. In 1994, the game first became available for PC MS-DOS, NEC PC-9801 and X68000, with a censored version ported to the Super Nintendo Entertainment System
in 1996 and later to the PC-FX, PlayStation and Sega Saturn in 1997. It was also adapted into illustrated novels and an anime miniseries.
</item 5>

<item 6>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 6>

<item 7>
Robodemons
Robodemons is an action video game with shooting elements that was released for the Nintendo Entertainment System by Color Dreams on December 20, 1989. Like all
Color Dreams games, Robodemons was not officially licensed by Nintendo.
</item 7>

<item 8>
Philips CD-i
Nintendo and Philips had established an agreement to co-develop a CD-ROM enhancement for the Super Nintendo Entertainment System due to licensing disagreements
with Nintendo's previous partner Sony (an agreement that produced a prototype console called the SNES-CD). While Philips and Nintendo never released such a
CD-ROM add-on, Philips was still contractually allowed to continue using Nintendo characters.
</item 8>

<item 9>
Nintendo Entertainment System
Nintendo was not as restrictive as Sega, which did not permit third-party publishing until Mediagenic in late summer 1988. Nintendo's intention, however, was to
reserve a large part of NES game revenue for itself. Nintendo required that they be the sole manufacturer of all cartridges, and that the publisher had to pay
in full before the cartridges for that game be produced. Cartridges could not be returned to Nintendo, so publishers assumed all the risk. As a result, some
publishers lost more money due to distress sales of remaining inventory at the end of the NES era than they ever earned in profits from sales of the games.
Because Nintendo controlled the production of all cartridges, it was able to enforce strict rules on its third-party developers, which were required to sign a
contract by Nintendo that would obligate these parties to develop exclusively for the system, order at least 10,000 cartridges, and only make five games per
year. A 1988 shortage of DRAM and ROM chips also reportedly caused Nintendo to only permit 25% of publishers' requests for cartridges. This was an average
figure, with some publishers receiving much higher amounts and others almost none.
</item 9>

<item 10>
Nintendo Entertainment System
This was an average figure, with some publishers receiving much higher amounts and others almost none. GameSpy noted that Nintendo's "iron-clad terms" made the
company many enemies during the 1980s. Some developers tried to circumvent the five game limit by creating additional company brands like Konami's Ultra Games
label; others tried circumventing the 10NES chip.
</item 10>
=== END ITEM id=178ea0a12e293366 ===
