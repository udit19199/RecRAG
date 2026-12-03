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

=== ITEM id=157d27c7894603de ===
Gold sentences and facts:
Sentence 0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 0.0: Rio Linda High School is a high school.
  Fact 0.1: Rio Linda High School is located in Rio Linda, Sacramento, CA.
  Fact 0.2: Rio Linda High School has an enrollment of 2,035 students.
  Fact 0.3: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 0.4: Rio Linda High School was formerly part of the Grant Unified School District.
Sentence 1: Rank State / Region Number of billionaires California 124 New York 93 Florida 44 5 Illinois 17 Texas 48 5 Connecticut 17 7 Washington 13 11 Pennsylvania 10 15 Wisconsin 9 13 Arizona 9 25 Virginia 5 23 Minnesota 5 9 Colorado 10 10 Massachusetts 10 29 North Carolina 16 Wyoming 9 33 Hawaii 51 Washington, D.C. 8 Michigan 11 12 Tennessee 10 19 New Jersey 8 14 Georgia (U.S. state) 9 24 Oklahoma 5 45 Alaska 0 38 New Hampshire 21 Ohio 6 32 Oregon 22 Arkansas 5 17 Maryland 8 42 Utah 26 Indiana 31 Nebraska 50 Vermont 0 27 Montana 30 Kansas 39 Rhode Island 34 Iowa 40 South Carolina 35 Kentucky 20 Missouri 6 36 Louisiana 43 West Virginia 49 North Dakota 0 28 Idaho 18 Nevada 8 37 Maine 41 South Dakota 47 Mississippi 0 48 New Mexico 0 44 Alabama 0 46 Delaware 0 -- Total United States 525
  Fact 1.0: The table lists the number of billionaires by state or region, with the total for the United States being 525.
  Fact 1.1: California had 124 billionaires.
  Fact 1.2: New York had 93 billionaires.
  Fact 1.3: Florida had 44 billionaires.
  Fact 1.4: The table lists 5 in Florida's row.
  Fact 1.5: Illinois had 17 billionaires.
  Fact 1.6: Texas had 48 billionaires.
  Fact 1.7: The table lists 5 in Texas's row.
  Fact 1.8: Connecticut had 17 billionaires.
  Fact 1.9: The table lists 7 in Connecticut's row.
  Fact 1.10: Washington had 13 billionaires.
  Fact 1.11: The table lists 11 in Washington's row.
  Fact 1.12: Pennsylvania had 10 billionaires.
  Fact 1.13: The table lists 15 in Pennsylvania's row.
  Fact 1.14: Wisconsin had 9 billionaires.
  Fact 1.15: The table lists 13 in Wisconsin's row.
  Fact 1.16: Arizona had 9 billionaires.
  Fact 1.17: The table lists 25 in Arizona's row.
  Fact 1.18: Virginia had 5 billionaires.
  Fact 1.19: The table lists 23 in Virginia's row.
  Fact 1.20: Minnesota had 5 billionaires.
  Fact 1.21: The table lists 9 in Minnesota's row.
  Fact 1.22: Colorado had 10 billionaires.
  Fact 1.23: The table lists 10 in Colorado's row.
  Fact 1.24: Massachusetts had 10 billionaires.
  Fact 1.25: The table lists 29 in Massachusetts's row.
  Fact 1.26: North Carolina had 16 billionaires.
  Fact 1.27: Wyoming had 9 billionaires.
  Fact 1.28: The table lists 33 in Wyoming's row.
  Fact 1.29: Hawaii had 5 billionaires.
  Fact 1.30: The table lists 51 in Hawaii's row.
  Fact 1.31: Washington, D.C. had 8 billionaires.
  Fact 1.32: Michigan had 11 billionaires.
  Fact 1.33: The table lists 12 in Michigan's row.
  Fact 1.34: Tennessee had 10 billionaires.
  Fact 1.35: The table lists 19 in Tennessee's row.
  Fact 1.36: New Jersey had 8 billionaires.
  Fact 1.37: The table lists 14 in New Jersey's row.
  Fact 1.38: Georgia had 9 billionaires.
  Fact 1.39: The table lists 24 in Georgia's row.
  Fact 1.40: Oklahoma had 5 billionaires.
  Fact 1.41: The table lists 45 in Oklahoma's row.
  Fact 1.42: Alaska had 0 billionaires.
  Fact 1.43: The table lists 38 in Alaska's row.
  Fact 1.44: New Hampshire had 21 billionaires.
  Fact 1.45: Ohio had 6 billionaires.
  Fact 1.46: The table lists 32 in Ohio's row.
  Fact 1.47: Oregon had 22 billionaires.
  Fact 1.48: Arkansas had 5 billionaires.
  Fact 1.49: The table lists 17 in Arkansas's row.
  Fact 1.50: Maryland had 8 billionaires.
  Fact 1.51: The table lists 42 in Maryland's row.
  Fact 1.52: Utah had 26 billionaires.
  Fact 1.53: Indiana had 31 billionaires.
  Fact 1.54: Nebraska had 50 billionaires.
  Fact 1.55: Vermont had 0 billionaires.
  Fact 1.56: The table lists 27 in Vermont's row.
  Fact 1.57: Montana had 30 billionaires.
  Fact 1.58: Kansas had 39 billionaires.
  Fact 1.59: Rhode Island had 34 billionaires.
  Fact 1.60: Iowa had 40 billionaires.
  Fact 1.61: South Carolina had 35 billionaires.
  Fact 1.62: Kentucky had 20 billionaires.
  Fact 1.63: Missouri had 6 billionaires.
  Fact 1.64: The table lists 36 in Missouri's row.
  Fact 1.65: Louisiana had 43 billionaires.
  Fact 1.66: West Virginia had 49 billionaires.
  Fact 1.67: North Dakota had 0 billionaires.
  Fact 1.68: The table lists 28 in North Dakota's row.
  Fact 1.69: Idaho had 18 billionaires.
  Fact 1.70: Nevada had 8 billionaires.
  Fact 1.71: The table lists 37 in Nevada's row.
  Fact 1.72: Maine had 41 billionaires.
  Fact 1.73: South Dakota had 47 billionaires.
  Fact 1.74: Mississippi had 0 billionaires.
  Fact 1.75: The table lists 48 in Mississippi's row.
  Fact 1.76: New Mexico had 0 billionaires.
  Fact 1.77: The table lists 44 in New Mexico's row.
  Fact 1.78: Alabama had 0 billionaires.
  Fact 1.79: The table lists 46 in Alabama's row.
  Fact 1.80: Delaware had 0 billionaires.
  Fact 1.81: The table total for the United States is 525 billionaires.
Sentence 2: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 2.0: The history of Sacramento, California began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848.
  Fact 2.1: Sacramento was founded around an embarcadero.
  Fact 2.2: John Sutter, Sr. constructed the embarcadero a few years before 1848.
  Fact 2.3: The embarcadero was at the confluence of the American and Sacramento Rivers.
  Fact 2.4: John Augustus Sutter, Jr. is the son of John Sutter, Sr.
Sentence 3: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 3.0: Rumors of the discovery of gold were confirmed in March 1848.
  Fact 3.1: Samuel Brannan, a San Francisco newspaper publisher and merchant, confirmed the rumors of gold.
  Fact 3.2: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 3.3: Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 3.4: Brannan shouted 'Gold! Gold! Gold from the American River!'

Retrieved items:
<item 1>
Millionaire
At the end of 2017, there were estimated to be just over 15 million US $millionaires or high - net - worth individual (HNWIs) in the world. The United States
had the highest number of HNWIs (5,047,000) of any country, while New York City had the most HNWIs (393,500) among cities.
</item 1>

<item 2>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 2>

<item 3>
The World's Billionaires
Charles Charles Koch $48.3 billion 81 United States Koch Industries 7000800000000000000 ♠ 8 Koch, David David Koch $48.3 billion 76 United States Koch
Industries 7001100000000000000 ♠ 10 Bloomberg, Michael Michael Bloomberg $47.5 billion 75 United States Bloomberg L.P.
</item 3>

<item 4>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 4>

<item 5>
New York City
Many Fortune 500 corporations are headquartered in New York City, as are a large number of foreign corporations. One out of ten private sector jobs in the city
is with a foreign company. New York City has been ranked first among cities across the globe in attracting capital, business, and tourists. This ability to
attract foreign investment helped New York City top the FDi Magazine American Cities of the Future ranking for 2013.
</item 5>

<item 6>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 6>

<item 7>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 7>

<item 8>
Melbourne
The discovery of gold in Victoria in mid 1851 led to the Victorian gold rush, and Melbourne, which served as the major port and provided most services for the
region, experienced rapid growth. Within months, the city's population had increased by nearly three-quarters, from 25,000 to 40,000 inhabitants. Thereafter,
growth was exponential and by 1865, Melbourne had overtaken Sydney as Australia's most populous city. Additionally, Melbourne along with the Victorian regional
cities of Ballarat and Geelong became the wealthiest cities in the world during the Gold Rush era.
</item 8>

<item 9>
List of U.S. states by the number of billionaires
Rank State / Region Number of billionaires California 124 New York 93 Florida 44 5 Illinois 17 Texas 48 5 Connecticut 17 7 Washington 13 11 Pennsylvania 10 15
Wisconsin 9 13 Arizona 9 25 Virginia 5 23 Minnesota 5 9 Colorado 10 10 Massachusetts 10 29 North Carolina 16 Wyoming 9 33 Hawaii 51 Washington, D.C. 8 Michigan
11 12 Tennessee 10 19 New Jersey 8 14 Georgia (U.S. state) 9 24 Oklahoma 5 45 Alaska 0 38 New Hampshire 21 Ohio 6 32 Oregon 22 Arkansas 5 17 Maryland 8 42 Utah
26 Indiana 31 Nebraska 50 Vermont 0 27 Montana 30 Kansas 39 Rhode Island 34 Iowa 40 South Carolina 35 Kentucky 20 Missouri 6 36 Louisiana 43 West Virginia 49
North Dakota 0 28 Idaho 18 Nevada 8 37 Maine 41 South Dakota 47 Mississippi 0 48 New Mexico 0 44 Alabama 0 46 Delaware 0 -- Total United States 525
</item 9>

<item 10>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 10>
=== END ITEM id=157d27c7894603de ===

=== ITEM id=2bdd63c8c7ac9742 ===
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
Fire and Rain (song)
``Fire and Rain ''is a folk rock song written and performed by James Taylor. Released on Warner Bros. Records as a single from his second album, Sweet Baby
James, in February 1970, the song follows Taylor's reaction to the suicide of Suzanne Schnerr, a childhood friend, and his experiences with drug addiction and
fame. After its release,`` Fire and Rain'' peaked at number two on RPM's Canada Top Singles chart and at number three on the Billboard Hot 100.
</item 1>

<item 2>
Just the Two of Us (Grover Washington Jr. song)
``Just the Two of Us ''Single by Grover Washington Jr. & Bill Withers from the album Winelight B - side`` Make Me a Memory (Sad Samba)'' Released February 1981
Recorded 1980 Genre R&B jazz Length 7: 23 (album version) 3: 58 (7 ''edit) Label Elektra Records Songwriter (s) Bill Withers, Ralph MacDonald, William Salter
Producer (s) Grover Washington Jr., Ralph MacDonald Grover Washington Jr. singles chronology ``Winelight'' (1980)`` Just the Two of Us ''(1981) ``Be Mine
(Tonight)'' (1982)`` Winelight ''(1980) ``Just the Two of Us'' (1981)`` Be Mine (Tonight) ''(1982)
</item 2>

<item 3>
You Were on My Mind
``You Were on My Mind ''is a popular song written by Sylvia Fricker in 1962 in a bathtub in a suite at the Hotel Earle in Greenwich Village. She wrote it in the
bathroom because`` it was the only place... the cockroaches would not go''. It was originally performed by Fricker and her then husband - to - be Ian Tyson as
the duo Ian & Sylvia and they recorded it for their 1964 album, Northern Journey. It was published in sheet form by M. Witmark & Sons of New York City in 1965.
In 1965 the song was covered in an up - tempo version, with slightly altered lyrics and melody by the California pop quintet We Five. Their recording reached #
3 on the Billboard Hot 100 chart in September 1965 and topped the Billboard easy listening chart for five weeks. Billboard ranked the record as the No. 4 song
of 1965. The performance by We Five is noteworthy for the gradual buildup in intensity, starting off somewhat flowing and gentle, increasing in intensity in the
third stanza and remaining so through the fourth stanza. The fifth and final stanza starts off gently and concludes very intensely, ending with a series of
guitar chords.
</item 3>

<item 4>
My Way
``My Way ''is a song popularized in 1969 by Frank Sinatra. Its lyrics were written by Paul Anka and set to the music of the French song`` Comme d'habitude''
co-composed and co-written (with Jacques Revaux), and performed in 1967 by Claude François. Anka's English lyrics are unrelated to the original French song. The
song was a success for a variety of performers including Sinatra, Elvis Presley, and Sid Vicious. Sinatra's version of ``My Way ''spent 75 weeks in the UK Top
40, a record which still stands.
</item 4>

<item 5>
Wild Thing (Tone Lōc song)
``Wild Thing ''Single by Tone Lōc from the album Lōc - ed After Dark Released January 1989 Recorded Genre Rap rock Length 4: 23 Label Delicious Vinyl Songwriter
(s) Anthony Terrell Smith, Matt Dike, Marvin Young Producer (s) Matt Dike, Michael Ross Tone Lōc singles chronology`` Wild Thing'' (1989) ``Funky Cold Medina
''(1989)`` Wild Thing'' (1989) ``Funky Cold Medina ''(1989)
</item 5>

<item 6>
Love Is the Right Place
"Love Is the Right Place" is a song written by Marcus Hummon and Tommy Sims, and recorded by American country music singer Bryan White. It was released in July
1997 as the first single from his album "The Right Place". The song peaked at number 4 on the U.S. country chart and at number 3 on the Canadian country chart.
It also peaked at number 1 on the Bubbling Under Hot 100 chart.
</item 6>

<item 7>
Just Got Started Lovin' You
"Just Got Started Lovin' You" is a song co-written and recorded by American country music artist James Otto. It was released in July 2007 as the first single
from his album "Sunset Man". On the Hot Country Songs chart dated for May 17, 2008, the song has also become Otto's first (and to date, his only) number-one
hit. The song was also the number one song on Billboard's year-end 2008 Hot Country Songs chart.
</item 7>

<item 8>
19 Somethin'
"19 Somethin'" is a song written by David Lee and Chris DuBois, and recorded by American country music singer Mark Wills. It was released in September 2002 as
the first single from his "Greatest Hits" album. The song spent six weeks at number one on the Hot Country Songs chart in early 2003. It also reached number 23
on the "Billboard" Hot 100 chart and was the longest-lasting of Wills's Number One hits. The song would go on to become the number two country song of the
Decade on Billboard's Hot Country Songs Chart.
</item 8>

<item 9>
Lazy Love
"Lazy Love" is a song by American recording artist Ne-Yo, premiere online on May 14, 2012. It officially impacted Urban radio on May 29, 2012 and was released
on June 12, 2012 by Motown Records for purchase as a digital download. It is the first single from his album "R.E.D." The music video for the song premiered on
June 11, 2012. The song peaked at #25 on the "Billboard" Hot R&B/Hip Hop Songs chart. The music video was directed by Diane Martel.
</item 9>

<item 10>
She Did It
"She Did It" is a song written and originally recorded by Eric Carmen in 1977. Carmen's single was a Top 40 hit on the "Billboard" Hot 100 chart, reaching
number 23. "She Did It" was covered in 1981 by actor and singer Michael Damian, who reached number 69 on the Hot 100 with his version.
</item 10>

<item 11>
Just Don't Want to Be Lonely
``Just Do n't Want to Be Lonely ''is a song written by Bobby Eli, John Freeman and Vinnie Barrett, originally recorded in 1973 by Ronnie Dyson and popularized
internationally by The Main Ingredient. Dyson's version reached No. 60 in the US Pop chart, No. 30 Adult Contemporary, and No. 29 in the US R&B chart. Its
flipside was`` Point of No Return,'' a song written by Tom Bell & Linda Creed.
</item 11>

<item 12>
I Belong to Me
"I Belong to Me" is a song by American recording artist Jessica Simpson from her fifth studio album, "A Public Affair". The song was written by Diane Warren and
produced by Stargate. It was released on September 26, 2006 by Epic Records, as the second single from the album. Originally the song was not included in the
standard version of the album, but was released in a version of Walmart as a bonus track. The lyrics of "I Belong to Me" is constructed in verse-chorus format
and focuses on the dissatisfaction of love.
</item 12>

<item 13>
You Belong to Me (1952 song)
The first 1952 recording of the song was by Joni James. She had seen the sheet music in the Woods Building in Chicago and the lyrics attracted her. She recorded
the song in February, 1952, in Chicago and it was released in March on the local Sharp Records label as her second single on August 5, 1952, after Jo Stafford,
Patti Page and Dean Martin had covered it. James' version also was issued on M-G-M Records for national distribution. The best - known early 1952 version of the
song was recorded after James' recording by Sue Thompson on Mercury's country label as catalog number 6407. It was soon covered by Patti Page, whose version was
issued by Mercury as catalog number 5899, with ``I Went to Your Wedding ''(a bigger Patti Page hit, reaching No 1) on the flip side. It entered the Billboard
chart on August 22, 1952, and lasted 12 weeks on the chart, peaking at No. 4.
</item 13>

<item 14>
Same Old Lang Syne
``Same Old Lang Syne ''is a song written and sung by Dan Fogelberg released as a single in 1980. It was also included on his 1981 album The Innocent Age. The
song is an autobiographical narrative ballad told in the first person and tells the story of two long - ago romantic interests meeting by chance in a grocery
store on Christmas Eve. The song peaked at # 9 on the Billboard Hot 100 Chart and is now frequently played during the holiday season and alongside traditional
Christmas songs.
</item 14>

<item 15>
What's in It for Me
"What's in It for Me" is a song written by Gary Burr and John Jarrard, and recorded by American country music artist John Berry. It was released in June 1994 as
the fourth single from the album "John Berry". The song reached number 5 on the U.S. "Billboard" Hot Country Singles & Tracks chart and peaked at number 2 on
the Canadian "RPM" Country Tracks chart.
</item 15>

<item 16>
I Feel Lucky
"I Feel Lucky" is a song co-written and recorded by American country artist Mary Chapin Carpenter. It was released in May 1992 as the first single from the
album "Come On Come On". The song reached number 4 on the "Billboard" Hot Country Singles & Tracks chart. The Chipettes recorded a cover of this song for the
1992 album "Chipmunks in Low Places". It was written by Carpenter and Don Schlitz.
</item 16>

<item 17>
What Kind of Love
"What Kind of Love" is a song co-written and recorded by American country music artist Rodney Crowell. It was released in June 1992 as the second single from
the album "Life Is Messy". The song reached number 11 on the U.S. "Billboard" Hot Country Singles & Tracks chart and peaked at number 2 on the "RPM" Country
Tracks in Canada.
</item 17>

<item 18>
We Don't Talk Anymore (Charlie Puth song)
``We Do n't Talk Anymore ''is a song produced and performed by American singer Charlie Puth from his debut studio album Nine Track Mind (2016). It contains
guest vocals from Selena Gomez. Jacob Kasher co-wrote the track with the artists. The song was released on May 24, 2016, as the third and final single from the
album. Musically, it is a pop song with tropical - inspired production.
</item 18>

<item 19>
Tantalizingly Hot
Tantalizingly Hot is the sixth album by American recording artist Stephanie Mills, released in 1982 and was produced by James Mtume & Reggie Lucas and Ashford &
Simpson. It was her first release, by default, on Casablanca Records. In 1981, oil magnate and industrialist Marvin Davis (1925–2004) and financier Marc Rich
(1934–2013) bought Twentieth Century-Fox Film Corporation, which owned her previous label, 20th Century-Fox Records, for a grand total of $703 million.
</item 19>

<item 20>
Happy Days (TV theme)
The song was first recorded in 1974 by Jim Haas with a group of other session singers for the first two seasons. These versions of the song were used only
during the closing credits of Seasons 1 and 2, with an updated version of ``Rock Around the Clock ''by Bill Haley and His Comets used as the opening theme. The
song was re-recorded in 1975 with different lyrics for both the opening and closing credits for Seasons 3 through 10. Pratt & McClain released the song as a
single in 1976 from their album Pratt & McClain Featuring Happy Days. Bobby Arvon recorded an updated version of the song in 1983 for the opening and closing
credits of Season 11, with the same lyrics as the version used for seasons 3 - 10.
</item 20>

<item 21>
By the Light of the Silvery Moon (song)
``By The Light of the Silvery Moon ''or`` By the Light of the Silv'ry Moon'' is a popular song. The music was written by Gus Edwards, and the lyrics by Edward
Madden. The song was published in 1909 and first performed on stage by Lillian Lorraine in the Ziegfeld Follies of 1909. It was one of a series of moon -
related Tin Pan Alley songs of the era. The song was also used in the short - lived Broadway show Miss Innocence (September 27 - October 9, 1909) when it was
sung by Frances Farr.
</item 21>

<item 22>
By Your Side (James Cottriall song)
"By Your Side" is a song by the English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital
download on 20 May 2011. It entered the Austrian Singles Chart at number 31, and has peaked to number 24. The song was produced by Doug Petty.
</item 22>

<item 23>
Love, Life and Feelings
Love, Life and Feelings is the 21st studio album from Shirley Bassey, released in 1976 on the United Artists label.
</item 23>

<item 24>
The One That Got Away (Katy Perry song)
Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song
positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah
Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang
makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer
- songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty
Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected.
</item 24>

<item 25>
Turn Around (5, 4, 3, 2, 1)
"Turn Around (5, 4, 3, 2, 1)" is a song by American rapper Flo Rida from his third studio album, "Only One Flo (Part 1)". It was released as the second single
on 8 November 2010 in the United States. The song contains samples of "Din Daa Daa" by German dance singer George Kranz, and "Oh Yeah" by Swiss electronica band
Yello. It debuted at number 98 on the "Billboard" Hot 100 and was featured prominently in the closing credits of "The Hangover Part II". It was the second such
use of a Flo Rida song in the closing credits of a film from "The Hangover" franchise—the first was "Right Round", which also featured DJ Frank E and was used
in the closing credits of "The Hangover".
</item 25>

<item 26>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 26>

<item 27>
One Last Time (Ariana Grande song)
"One Last Time" is a song recorded by American singer Ariana Grande for her second studio album "My Everything". It was written by David Guetta, Savan Kotecha,
Giorgio Tuinfort, Rami Yacoub, and Carl Falk. The song was produced by the latter two, with Tuinfort serving as a co-producer and Ilya serving both as a
co-producer and vocal producer. "One Last Time" was first released on the iTunes Store on August 22, 2014 as the second promotional single from the album. On
February 10, 2015, the song was sent to contemporary hit radio as the fifth and final single from the album. A French version of the song featuring French
singer Kendji Girac, alternatively titled "Attends-moi", was released on February 16, 2015 in France, Belgium and Switzerland. It is also included on the deluxe
version of Girac's debut studio album "Kendji" (2015). An Italian version of the song featuring Italian rapper Fedez was released on May 26, 2015 only in Italy.
</item 27>

<item 28>
I Think I Love You
``I Think I Love You ''is a song composed by songwriter Tony Romeo in 1970. It was released as the debut single by The Partridge Family pop group, featuring
David Cassidy on lead vocals and Shirley Jones on background vocals. The Partridge Family version was a number - one hit on the Billboard Hot 100 in November
1970. The alternative rock band Voice of the Beehive scored a hit cover version of their own in 1991. There have also been many other cover versions of this
song, most notably, Perry Como, Kaci, Katie Cassidy, Paul Westerberg, Constantine Maroulis, and the new In Search of the Partridge Family cast on VH1.
</item 28>

<item 29>
I Got a Feelin' (Billy Currington song)
"I Got a Feelin'" is a song co-written and recorded by American country music singer Billy Currington. It was released in January 2004 as the second and final
single from his 2003 self-titled debut album. The song peaked at number 5 on the U.S. "Billboard" Hot Country Songs chart in mid-2004. It also reached number 50
on the "Billboard" Hot 100. Currington wrote this song with Casey Beathard and Carson Chamberlain.
</item 29>

<item 30>
I Sang Dixie
"I Sang Dixie" is a song written and recorded by American country music artist Dwight Yoakam. It was released in October 1988 as the second single from his
album "Buenas Noches from a Lonely Room". In 1989, "I Sang Dixie" went to number one on the US Country chart.
</item 30>

<item 31>
Dirt Road Anthem
``Dirt Road Anthem ''Single by Jason Aldean from the album My Kinda Party Released April 4, 2011 Format Digital download Recorded Genre Country rap Length 3: 50
Label Broken Bow Songwriter (s) Brantley Gilbert Colt Ford Producer (s) Michael Knox Jason Aldean singles chronology`` Do n't You Wanna Stay'' (2010) ``Dirt
Road Anthem ''(2011)`` Tattoos on This Town'' (2011) ``Do n't You Wanna Stay ''(2010)`` Dirt Road Anthem'' (2011) ``Tattoos on This Town ''(2011) Alternative
cover
</item 31>

<item 32>
Up Where We Belong
``Up Where We Belong ''is a song written by Jack Nitzsche, Buffy Sainte - Marie and Will Jennings that was recorded by Joe Cocker and Jennifer Warnes for the
1982 film An Officer and a Gentleman. It reached record stores in July of that year to coincide with the release of the film. The song is about the belief that
love can withstand the struggles of a relationship and make it stronger.
</item 32>

<item 33>
Here Comes the Hotstepper
``Here Comes the Hotstepper ''is a song co-written and recorded by Jamaican dancehall artist Ini Kamoze. It was released as the lead single from his 1994 album
Here Comes the Hotstepper.
</item 33>

<item 34>
I'm Lovin' It (song)
``I'm Lovin 'It ''is a song recorded by American singer - songwriter Justin Timberlake. It was written by Pusha T and produced by The Neptunes.
</item 34>

<item 35>
That Wasn't Me
"That Wasn't Me" is a song by American recording artist Brandi Carlile. The song serves as the lead single off Carlile's fourth studio album, "Bear Creek".
</item 35>

<item 36>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 36>

<item 37>
Light It Up (Luke Bryan song)
``Light It Up ''is a song by American country music artist Luke Bryan. It is the lead single to his sixth studio album, What Makes You Country. Bryan wrote the
song with Brad Tursi of the band Old Dominion.
</item 37>

<item 38>
Smile (James Cottriall song)
"Smile" is a song by English musician James Cottriall, from his second studio album "Love Is Louder". It was released in Austria as a digital download on 11
November 2011. It entered the Austrian Singles Chart at number 48, and has peaked to number 12.
</item 38>

<item 39>
All by Myself
``All by Myself ''is a song by American artist Eric Carmen released in 1975. The verse is based on the second movement (Adagio sostenuto) of Sergei
Rachmaninoff's Piano Concerto No. 2 in C minor, Opus 18. The chorus is borrowed from the song`` Let's Pretend'', which Carmen wrote and recorded with the
Raspberries in 1972.
</item 39>

<item 40>
Feelin' Stronger Every Day
"Feelin' Stronger Every Day" is a song written by Peter Cetera and James Pankow for the group Chicago and recorded for their album "Chicago VI" (1973). The
first single released from that album, it reached #10 on the U.S. "Billboard" Hot 100.
</item 40>

<item 41>
Turn Me On (Mark Dinning song)
``Turn Me On ''Single by Norah Jones from the album First Sessions / Come Away with Me Released 2003 Format CD single Recorded 2002 Genre Jazz, pop Length 2: 34
Label Blue Note Songwriter (s) John D. Loudermilk Producer (s) Lee Alexander, Norah Jones Norah Jones singles chronology`` Come Away with Me'' (2003) ``Turn Me
On ''(2003)`` Sunrise'' (2004) ``Come Away with Me ''(2003)`` Turn Me On'' (2004) ``Sunrise ''(2004)
</item 41>

<item 42>
Heart Like Mine
"Heart Like Mine" is a song co-written and recorded by American country music artist Miranda Lambert. It was released in January 2011 as the fifth and final
single from her 2009 album "Revolution". Lambert co-wrote this song with Ashley Monroe and Travis Howard.
</item 42>

<item 43>
You Dropped a Bomb on Me
``You Dropped a Bomb on Me ''is an electrofunk song performed by The Gap Band, released in 1982 on producer Lonnie Simmons' label, Total Experience Records. It
reached # 2 on the Billboard R&B charts, # 39 on the dance charts and # 31 on the Billboard Hot 100. In addition to the single release, the song was featured on
the band's 1982 album IV.
</item 43>

<item 44>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 44>

<item 45>
Just One Last Time
"Just One Last Time" is a song performed by French DJ and music producer David Guetta, featuring vocals from Swedish vocal duo Taped Rai. The track was released
as the second single from the re-release of "Nothing but the Beat", 2.0, and serves as the album's eighth single overall. The song was released via digital
download on November 15, 2012, and was released as a CD single on February 8, 2013. The song is used as the theme song for the film "A Good Day to Die Hard"
(2013).
</item 45>

<item 46>
The Joey Heatherton Album
The Joey Heatherton Album is a 1972 album by Joey Heatherton. Her cover of the 1957 Ferlin Husky song "Gone" became a minor hit, but the album didn't do
particularly well. Tony Scotti and Tommy Oliver produced and arranged it. It was mixed by Michael Lloyd.
</item 46>

<item 47>
Hungry Eyes
``Hungry Eyes ''is a song performed by American artist Eric Carmen, a former member of the band Raspberries, and was featured in the film Dirty Dancing (1987).
The song was recorded at Beachwood Studios in Beachwood, Ohio in 1987.`` Hungry Eyes'' peaked at # 4 on the Billboard Hot 100 chart and # 3 on the Cash Box Top
100 in 1988. The power ballad was not released commercially in the UK, but it managed to peak at # 82 in January 1988, having charted purely on import sales.
</item 47>

<item 48>
Ain't Living Long Like This
Ain't Living Long Like This is the debut studio album by American country music singer-songwriter Rodney Crowell, released in 1978 by Warner Bros. Records. It
failed to enter the Top Country Albums chart. The songs, "Elvira", "Baby Better Start Turnin' 'Em Down" and "(Now and Then, There's) A Fool Such as I" were
released as singles but they all failed to chart within the top 40. Despite this, "Ain't Living Long Like This" is considered one Crowell's best and most
influential albums. Brett Hartenbach of Allmusic says it ""not only showcases his songwriting prowess, but also his ability to deliver a song, whether it's one
of his own or the work of another writer"". Most of the songs on this album were later covered by other artists including The Oak Ridge Boys and Alan Jackson.
When the album was re-released in 2002 the font on the cover was enlarged to make it more legible.
</item 48>

<item 49>
He Wasn't Man Enough
"He Wasn't Man Enough" is a song by American R&B recording artist and songwriter Toni Braxton and released by LaFace Records on March 7, 2000 as the lead single
from her third studio album, "The Heat" (2000). The song was produced by Rodney "Darkchild" Jerkins. "He Wasn't Man Enough" is an uptempo dance-pop and R&B
inspired song that differs in genre from Braxton's previous ballads.
</item 49>

<item 50>
Foolin' Myself
Foolin' Myself is an album of trio performances by the American jazz pianist Jaki Byard recorded in 1988 and released on the Italian Soul Note label.
</item 50>

<item 51>
I'm Leaving It Up to You
``I'm Leaving It Up to You ''Single by Dale & Grace from the album I'm Leaving It Up to You B - side`` Stop and Think It Over'' Released September 1963 Format
45 rpm Recorded 1963 Genre Pop, doo - wop Length 2: 13 Label Montel Songwriter (s) Don F. Harris, Dewey Terry Producer (s) Sam Montel Dale & Grace singles
chronology ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964) ``I'm Leaving It Up to You ''(1963)`` Stop and Think It Over'' (1964)
</item 51>

<item 52>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 52>

<item 53>
In the Heat of the Night (TV series)
The theme song, ``In the Heat of the Night, ''was recorded by Quincy Jones, and is usually paired with`` They Call Me Mr. Tibbs'' on albums. Bill Champlin of
the band Chicago sang the opening theme song for the television series.
</item 53>

<item 54>
Just to See You Smile
``Just to See You Smile ''is a song written by Mark Nesler and Tony Martin, and performed by American country music artist Tim McGraw. It was released in August
1997 as the third single from McGraw's fourth studio album Everywhere. Having spent 42 weeks on the Billboard chart, it set what was then a record for being the
longest - running single on the Billboard country chart since the inception of Nielsen SoundScan in 1990. It was also the longest chart run for any country
single in the 1990s.
</item 54>

<item 55>
Talk to Me (Anita Baker song)
"Talk to Me" is a 1990 song by American recording artist Anita Baker. The song was released as the lead single in support of her "platinum" selling album,
"Compositions". "Talk to Me" became a top five R&B hit, peaking at number three on "Billboard's" Hot Black Singles and number four on Adult Contemporary Songs.
</item 55>

<item 56>
Get Right with the Man
Get Right with the Man is the fourth studio album released by American musical duo Van Zant. It was released in 2005 by Columbia Records. It peaked at number 2
on the Top Country Albums chart, and was certified Gold by the RIAA. The album includes the singles "Help Somebody", "Nobody Gonna Tell Me What to Do" and
"Things I Miss the Most".
</item 56>

<item 57>
Take It to the Limit (Eagles song)
The song was written by Eagles' members Randy Meisner, Don Henley and Glenn Frey. Meisner, who sang lead on it, says the song began as his solo composition. As
it remained unfinished when time came for the One of These Nights album to be recorded, Henley and Frey assisted Meisner in completing it. Meisner's performance
of the song was popular with the audience in Eagles' concerts, but disputes over his reluctance to perform it would also directly lead to Meisner's departure
from the band.
</item 57>

<item 58>
That Ain't No Way to Go
``That Ai n't No Way To Go ''Single by Brooks & Dunn from the album Hard Workin 'Man B - side`` I Ca n't Put Out This Fire'' Released March 28, 1994 Format CD
Single, 7 ''Recorded 1992 -- 1993 Genre Country Length 3: 37 Label Arista 12669 Songwriter (s) Kix Brooks Don Cook Ronnie Dunn Producer (s) Don Cook Scott
Hendricks Brooks & Dunn singles chronology ``Rock My World (Little Country Girl)'' (1993)`` That Ai n't No Way To Go ''(1994) ``She's Not the Cheatin' Kind''
(1994)`` Rock My World (Little Country Girl) ''(1993) ``That Ai n't No Way To Go'' (1994)`` She's Not the Cheatin 'Kind ''(1994)
</item 58>

<item 59>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 59>

<item 60>
Soon (Tanya Tucker song)
"Soon" is a song written by Bob Regan and Casey Kelly, and recorded by American country music artist Tanya Tucker. It was released in October 1993 as the first
single and title track from the album "Soon". The song reached #2 on the "Billboard" Hot Country Singles & Tracks chart.
</item 60>

<item 61>
Still Swingin'
Still Swingin' is a song by the American rock band Papa Roach released as the first single from their album "The Connection" on June 24, 2012. The single was
well received by the fans for the return of the rap-style vocals of the band's early work. The track was produced by Tylias, an indie dubstep and hip-hop
producer from the underground of the music scene. The embrace of this aggregate had polarized opinions, some calling it new and fresh to the songs and another
calling it an aberration of their style and even the band, but mostly it was well received. A music video was released on August 30 as lead singer Jacoby
Shaddix recovered from a vocal surgery.
</item 61>

<item 62>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 62>

<item 63>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 63>

<item 64>
Tryin' to Live My Life Without You
``Trying to Live My Life Without You ''or`` Tryin 'to Live My Life Without You'' is a song written by Eugene Williams, originally popularized by soul singer
Otis Clay. In early 1973 it reached # 102 on the Billboard Bubbling Under chart. It has since been covered by several other artists, most notably Bob Seger on
his 1981 Nine Tonight album, and Brinsley Schwarz. On February 17, 1973, Clay performed the song on Soul Train.
</item 64>

<item 65>
Let the Jukebox Keep On Playing
"Let the Jukebox Keep On Playing" is a 1955 country song written by Carl Perkins. It was released on October 22, 1955 by Sun Records as a 78 and 45 single, 224,
b/w "Gone, Gone, Gone". The song was a follow-up to "Turn Around", released on Flip.
</item 65>

<item 66>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 66>

<item 67>
Feelin' the Same Way
"Feelin' the Same Way" is a name of a song by Norah Jones released on her debut album "Come Away with Me". It was written by the songwriter Lee Alexander. The
song charted at number 72 on the UK Singles Chart, but it was not as successful as its successor, "Come Away with Me". The song was the second single released
from "Come Away with Me".
</item 67>

<item 68>
Till dom ensamma
Till dom ensamma is a song written by Mauro Scocco, and recorded by himself on the 1991 album Dr. Space dagbok, and released as a single the same year.
</item 68>

<item 69>
I'm Gonna Love You Through It
``I'm Gonna Love You Through It ''is a song written by Ben Hayslip, Sonya Isaacs and Jimmy Yeary and recorded by American country music artist Martina McBride.
It was released in July 2011 as the second single from her album Eleven. On November 30, 2011, the song received a nomination at the 54th Grammy Awards for Best
Country Solo Performance.
</item 69>

<item 70>
Cry Me a River (Justin Timberlake song)
As the blonde woman returns, he follows her around the house and hides in a closet as she showers. He gets closer to her and touches the glass surrounding the
shower. The blonde woman senses someone in the room and turns around, but Timberlake is gone. She leaves the bathroom and goes into her bedroom, where the video
he made with his new lover plays on the television.
</item 70>

<item 71>
When I Could Come Home to You
"When I Could Come Home to You" is a song co-written and recorded by American country music artist Steve Wariner. It was released in October 1989 as the third
single from the album "I Got Dreams". The song reached #5 on the "Billboard" Hot Country Singles chart. Wariner wrote the song with Roger Murrah.
</item 71>

<item 72>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 72>

<item 73>
Followin' a Feelin'
Followin' a Feelin' is the third studio album by Australian country music artist Sherrié Austin. It was released in 2001 by WE Records and peaked at No. 43 on
the "Billboard" Top Country Albums chart. The album's only charted single was a cover of Dolly Parton's "Jolene". Austin's version of the song reached No. 55 on
the Hot Country Songs charts in July 2001.
</item 73>

<item 74>
If There Was a Way
If There Was a Way is the fourth album by Dwight Yoakam. Five of its tracks would rise into the Top 40 of the Billboard Hot Country Singles chart in 1991 and
1992. They were "Turn It On, Turn It Up, Turn Me Loose" at No. 11, "You're the One" at No. 5, "Nothing's Changed Here" at No. 15, "It Only Hurts When I Cry" at
No. 7 "Send a Message to My Heart", (a duet with fellow Pikeville, Kentucky native Patty Loveless) at No. 47, and finally the No. 18 "The Heart That You Own".
"Takes a Lot to Rock You" was also made into a music video. The album rose to No. 7 on the Country Albums chart.
</item 74>

<item 75>
Tom Flannery
Tom Flannery (born July 12, 1966) is an American singer-songwriter and playwright from Scranton, Pennsylvania, United States. AllMusic has called him "one of
the most gifted songwriters to emerge at the turn of the century."
</item 75>

<item 76>
Good Love (Sheek Louch song)
"Good Love" is a song by American rapper Sheek Louch, released as the first single from his third album "Silverback Gorilla" (2008). The song samples "Tonight
Is The Night" by Betty Wright and was produced by Red Spyda. The song is about him touring and meeting different women but all he is really looking for is "Good
Love". The song was ranked #30 on the www.about.com "Top 100 Rap Songs of 2008".
</item 76>

<item 77>
Shut Up and Dance (Walk the Moon song)
The music video, a 1980s club - themed movie - style music video, was released on YouTube on October 23, 2014. It stars professional dancer Lauren Taft
alongside Petricca.
</item 77>

<item 78>
Lovin' All Night
"Lovin' All Night" is a song written and performed by American country music artist Rodney Crowell. It was released in March 1992 as the first single from his
album "Life Is Messy". The song peaked at number 10 on the Billboard Hot Country Singles and Tracks chart.
</item 78>

<item 79>
I'm Lovin' It (song)
``I'm Lovin 'It ''Single by Justin Timberlake from the album Live From London B - side`` Last Night'' Released November 20, 2003 (2003 - 11 - 20) Format Digital
download maxi single Recorded 2003 Length 3: 42 Label Jive Songwriter (s) Pusha T Pharrell Williams Stars Hollow Andreas Forberger Franco Tortora Producer (s)
The Neptunes Justin Timberlake singles chronology ``Señorita ''(2003)`` I'm Lovin' It'' (2003) ``Signs ''(2005)`` Señorita'' (2003) ``I'm Lovin 'It ''(2003)``
Signs'' (2005)
</item 79>

<item 80>
Love Someone Like Me
"Love Someone Like Me" is a song co-written and recorded by American country music artist Holly Dunn. It was released in May 1987 as the first single from the
album "Cornerstone". The song reached #2 on the "Billboard" Hot Country Singles & Tracks chart. The song was written by Dunn and Radney Foster.
</item 80>

<item 81>
I'm Feelin' U
In May 2007, "I'm Feelin' U" was released also on single on Soulfuric Recordings with four remixes, of which one was produced also by Ron Carroll. The rest
three were mixed by DJ Fudge and Brian Tappert.
</item 81>

<item 82>
Don't Turn Off the Lights
"Don't Turn Off the Lights" is a pop song by Enrique Iglesias from his 2001 album, "Escape". The song was written by Iglesias, Kara DioGuardi, Steve Morales and
Dave Siegel and was released as the third single from the album in the United States, Canada, Australia and New Zealand. The song was produced by Steve Morales.
Musician Aaron Fishbein created the main guitar riff and recorded all the guitar parts.
</item 82>

<item 83>
Never Gonna Fall in Love Again
"Never Gonna Fall in Love Again" is a song co-written and recorded by American pop rock artist Eric Carmen. It was released as the second single from Carmen's
self-titled debut solo album, the song peaked at number 11 on the US "Billboard" Hot 100 chart in June 1976, remaining in the Top 40 for ten weeks. The song
reached number one on the "Billboard" Easy Listening chart. In Canada, it was a number-one hit on both charts.
</item 83>

<item 84>
I'll Be Over You
``I'll Be Over You ''is a hit single by the American rock band Toto. Released as the lead single from their 1986 album, Fahrenheit, the song reached number
eleven on the Billboard Hot 100 chart in 1986. Lead vocals were sung by guitarist Steve Lukather, who co-wrote the song with hit songwriter Randy Goodrum (one
of several collaborations between the two). Guest musician Michael McDonald provided the vocal counterpoint on the recording.
</item 84>

<item 85>
Here I Am (Patty Loveless song)
"Here I Am" is a song written by Tony Arata, and recorded by American country music artist Patty Loveless. It was released in November 1994 as the second single
from her album "When Fallen Angels Fly". The song reached a number 4 peak in February 1995.
</item 85>

<item 86>
My Toot Toot
``My Toot Toot ''also popularly known as`` Do n't Mess with My Toot Toot'' or ``(Do n't Mess with) My Toot Toot ''is a song written by Sidney Simien and
performed by him under his stage name Rockin 'Sidney. Simien wrote the song and released it on the Maison de Soul Records label in Ville Platte, Louisiana. In
October 1984, he included the tune on his third album, My Zydeco Shoes Got the Zydeco Blues, recording the entire album at his home studio in Lake Charles and
playing all the instruments himself.
</item 86>

<item 87>
Me and Julio Down by the Schoolyard
``Me and Julio Down by the Schoolyard ''is a song by American singer - songwriter Paul Simon. It was the second single from his second self - titled studio
album (1972), released on Columbia Records.
</item 87>

<item 88>
My Baby's Got Good Timing
"My Baby's Got Good Timing" is a song co-written and recorded by American country music artist Dan Seals. It was released in October 1984 as the second single
from his album "San Antone". It peaked at #2, thus becoming his first top 5 hit. The song was written by Seals and Bob McDill.
</item 88>

<item 89>
All the Fun
"All the Fun" is a song co-written and recorded by American country music artist Paul Overstreet. It was released in July 1989 as the third single from his
album "Sowin' Love". The song reached #5 on the "Billboard" Hot Country Singles & Tracks chart in November 1989. It was written by Overstreet and Taylor Dunn.
</item 89>

<item 90>
This Is What It Feels Like
``This Is What It Feels Like ''is a song by Dutch DJ and record producer Armin van Buuren. It features the vocals from Canadian singer and songwriter Trevor
Guthrie. The song was released in the Netherlands by Armada Music as a digital download on 29 April 2013 as the second single from van Buuren's fifth studio
album Intense. It became a top 10 hit in ten countries. In the Netherlands, the song peaked at number 3 on the Dutch Top 40.`` This Is What It Feels Like''
became van Buuren's first top 10 hit in the United Kingdom, peaking at number 6 on the UK Singles Chart.
</item 90>

<item 91>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 91>

<item 92>
Addicted (Ace Young song)
"Addicted" is Ace Young's second single, after his 2006 song "Scattered". "Addicted" is the first and only single from his self-titled 2008 CD. The song was
written by Desmond Child and Andreas Carlsson, who was part of the team who wrote for the Backstreet Boys. It was produced by Desmond Child.
</item 92>

<item 93>
Missing You (Diana Ross song)
``Missing You ''is a song performed by Diana Ross. The third single released (in 45 - rpm format) from her 1984 album Swept Away, the song had been written,
composed, and produced by Lionel Richie as a tribute to Marvin Gaye, who was murdered by his father earlier that year.
</item 93>

<item 94>
Love Hurts
The song was introduced in December 1960 as an album track on A Date with The Everly Brothers, but was never released as a single (A-side or B - side) by the
Everlys. The first hit version of the song was by Roy Orbison, who earned Australian radio play, hitting the Top Five of that country's singles charts in 1961.
A recording by Emmylou Harris and Gram Parsons was included on Parsons' posthumously released Grievous Angel album. After Parsons' 1973 death, Harris made the
song a staple of her repertoire, and has included it in her concert set lists from the 1970s to the present. Harris has since re-recorded the song twice.
</item 94>

<item 95>
You're Still the One
It depicts Twain on a beach at night and features model John Devoe, who later appeared in her video for ``That Do n't Impress Me Much ''. The video received
heavy rotation, it was Twain's first video to be played on non-country - specific stations such as MTV, VH1, and MuchMusic. The video won awards at the
Billboard Music Video Awards, VH1 Viewer's Choice Awards, and was nominated for an MTV Video Music Award. Two versions of the video were made, one with the
'Original Album Version', released to country channels, and the 'International Version' released to pop and international stations. The 'International Version'
of the video is available on Twain's DVD The Platinum Collection.
</item 95>

<item 96>
Here Come the Girls (song)
"Here Come the Girls" is a song written by Allen Toussaint and originally recorded by Ernie K-Doe and released in 1970. It failed to chart at that time.
</item 96>

<item 97>
My Moment (Rebecca Black song)
"My Moment" is a song by American recording artist Rebecca Black. It is a self-empowerment follow-up song to her first single "Friday", addressed to the
"haters" who criticized her previous release. The song was written and produced by Brandon "Blue" Hamilton and Quinton Tolbert, and co-produced by Charlton
Pettus. It was released on the iTunes Store under the label RB Records as Black's second single on July 19, 2011. RB Records was established by Black herself,
after disputes over ownership and distribution of her previous single, "Friday".
</item 97>

<item 98>
Don't Wanna Fall in Love
``Do n't Wanna Fall in Love ''Single by Jane Child from the album Jane Child Released February 10, 1990 (USA) April 11, 1990 (UK) Format CD single Recorded 1988
- 1989 Genre R&B, synthpop, new jack swing Length 4: 07 Label Warner Bros. Songwriter (s) Jane Child Producer (s) Jane Child Jane Child singles chronology``
Welcome to the Real World'' (1990) ``Do n't Wanna Fall in Love ''(1990)`` Welcome to the Real World (reissue)'' (1990) ``Welcome to the Real World ''(1990)`` Do
n't Wanna Fall in Love'' (1990) ``Welcome to the Real World (reissue) ''(1990)
</item 98>

<item 99>
Roberta Flack
On her own, Flack scored her second # 1 hit in 1973, ``Killing Me Softly with His Song ''written by Charles Fox and Norman Gimbel, and originally performed by
Lori Lieberman. It was awarded both Record of the Year and Best Pop Vocal Performance, Female at the 1974 Grammy Awards. Its parent album was Flack's biggest -
selling disc, eventually earning double platinum certification. In 1974, Flack released`` Feel Like Makin 'Love,'' which became her third and final # 1 hit to
date on the Hot 100. That same year, Flack sang the lead on a Sherman Brothers song called ``Freedom '', which featured prominently at the opening and closing
of the movie Huckleberry Finn.
</item 99>

<item 100>
You Can't Take the Honky Tonk Out of the Girl
"You Can't Take the Honky Tonk Out of the Girl" is a song written by Bob DiPiero and Bart Allmand, and recorded by American country music duo Brooks & Dunn. It
was released in September 2003 as the second single from their album "Red Dirt Road". It reached number 3 in early 2004.
</item 100>
=== END ITEM id=2bdd63c8c7ac9742 ===
