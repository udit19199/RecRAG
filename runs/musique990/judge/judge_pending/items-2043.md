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

=== ITEM id=dd00edd3f8e8ad82 ===
Gold sentences and facts:
Sentence 0: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 0.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 0.1: Minneapolis lies just north of the confluence of the Mississippi River with the Minnesota River.
  Fact 0.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 0.3: Minneapolis is abundantly rich in water.
  Fact 0.4: Minneapolis has 13 lakes.
  Fact 0.5: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 0.6: Many of Minneapolis's bodies of water are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 0.7: Minneapolis was once the world's flour milling capital.
  Fact 0.8: Minneapolis was once a hub for timber.
  Fact 0.9: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 0.10: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 0.11: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 0.12: Minneapolis is an integral link to the global economy.
  Fact 0.13: Minneapolis is categorized as a global city.
Sentence 1: Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
  Fact 1.0: Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota.
  Fact 1.1: John 'Spider' Koerner played guitar and sang vocals in Koerner, Ray & Glover.
  Fact 1.2: Dave 'Snaker' Ray played guitar and sang vocals in Koerner, Ray & Glover.
  Fact 1.3: Tony 'Little Sun' Glover played harmonica in Koerner, Ray & Glover.
  Fact 1.4: Koerner, Ray & Glover were notable figures of the revival of folk music and blues in the 1960s.
Sentence 2: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 2.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 2.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 2.2: The Mississippi River flows entirely in the United States, although its drainage basin reaches into Canada.
  Fact 2.3: The Mississippi River rises in northern Minnesota.
  Fact 2.4: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico.
  Fact 2.5: The Mississippi's watershed, with its many tributaries, drains all or parts of 31 U.S. states and 2 Canadian provinces.
  Fact 2.6: The Mississippi's watershed lies between the Rocky and Appalachian Mountains.
  Fact 2.7: The Mississippi River ranks as the fourth-longest river in the world.
  Fact 2.8: The Mississippi River ranks as the fifteenth-largest river in the world by discharge.
  Fact 2.9: The Mississippi River borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
Sentence 3: Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
  Fact 3.0: Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover.
  Fact 3.1: Lots More Blues, Rags and Hollers was released in 1964.

Retrieved items:
<item 1>
Box of Rain
``Box of Rain ''is a song by the Grateful Dead, from their 1970 album American Beauty. The song was composed by bassist Phil Lesh and lyricist Robert Hunter,
and sung by Lesh. In later years, the song was a favorite and the crowd would shout`` Let Phil sing!'' to hear the song.
</item 1>

<item 2>
Where Dead Voices Gather
Where Dead Voices Gather is a book by Nick Tosches. It is, in part, a biography of Emmett Miller, one of the last minstrel singers. Just as importantly, it
depicts Tosches' search for information about Miller, about whom he initially wrote in his book "Country: The Twisted Roots of Rock and Roll". It is also a
study of minstrelsy and its connection to American folk music, country music, the blues and ultimately, rock and roll. In that way, it is a companion volume to
his other books of music journalism, "Country" and "Unsung Heroes of Rock N' Roll".
</item 2>

<item 3>
KMJQ
KMJQ, (Majic 102.1), is an Urban Adult Contemporary-formatted radio station located in Houston, Texas. Owned by Radio One, it is one of the most well-programmed
heritage urban contemporary stations in the U.S. and has a strong listenership repertoire among listeners in Houston. Co-owned with KBXX and KROI, its studios
are located in the Greenway Plaza district, and its 100 kW transmitter is based outside Missouri City, Texas. It is one of the high-ranking stations in Greater
Houston, commanding a Top 5 position according to Arbitron, with KMJQ sometimes reaching number-one on many reports.
</item 3>

<item 4>
K. B. Blues
K. B. Blues is an album by guitarist Kenny Burrell recorded in 1957 and originally released on the Japanese Blue Note label in 1979. The tracks were reissued on
CD as part of "" but incorrectly identified as being recorded in 1956.
</item 4>

<item 5>
Jolly, Texas
Jolly is a city in Clay County, Texas, United States. It is part of the Wichita Falls, Texas Metropolitan Statistical Area. The population was 172 at the 2010
census.
</item 5>

<item 6>
Bowling Green Ballpark
Bowling Green Ballpark was designed by architectural firm DLR Group. The outfield wall in Bowling Green Ballpark is unique in that it is concave in right-center
because of the shape of a pre-existing road behind the field. The large video board in right-center includes a 16-foot by 32-foot video screen. Embedded in the
left field wall is a 6-foot by 68-foot LED display board, behind which is a picnic area. There are two grass lawn seating areas- one in left-center and one at
the right field line. The kids play area boasts an inflatable customized with the Hot Rods' logo, a carousel, and a playground. The Reinhart Club is a bar
located on suite level directly behind home plate. Also on the suite level are 10 suites, the Hall of Fame suite, and a party deck, The Coca-Cola Deck.
</item 6>

<item 7>
Charlotte Rangers
The Charlotte Rangers, based in Port Charlotte, Florida, were an American minor league baseball team that existed from 1987 through 2002. The team played at
Charlotte County Stadium as a Class A Florida State League affiliate of the Texas Rangers, who at the time made their spring training base in Port Charlotte.
</item 7>

<item 8>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 8>

<item 9>
Globe Life Field
Globe Life Field is a baseball park under construction in Arlington, Texas. It will serve as the home of the Texas Rangers of Major League Baseball. Globe Life
and Accident Insurance Company, a subsidiary of McKinney, Texas - based Torchmark Corporation, owns the naming rights for the facility through 2048. The new
ballpark is going to be constructed across the street just south of Globe Life Park.
</item 9>

<item 10>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf's basin is roughly oval and is approximately 810 nautical
miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida Straits
between the U.S. and Cuba, and with the Caribbean (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and Cuba. With the
narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km (615,000 sq mi).
Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion Imperial gallons,
660 quadrillion US gallons, 2.5 million km or 600,000 cu mi).
</item 10>

<item 11>
You Can't Take the Honky Tonk Out of the Girl
"You Can't Take the Honky Tonk Out of the Girl" is a song written by Bob DiPiero and Bart Allmand, and recorded by American country music duo Brooks & Dunn. It
was released in September 2003 as the second single from their album "Red Dirt Road". It reached number 3 in early 2004.
</item 11>

<item 12>
Orange Bay
Orange Bay is the name of two small bays in Jamaica. One is located at in the parish of Westmoreland, to the north of the resort town of Negril. The other is at
in the east, in the parish of Portland, 15 miles west of the capital, Port Antonio. Here the name is shared by a small village on the shore of the bay.
</item 12>

<item 13>
Gerry McAvoy
John Gerrard McAvoy (born 19 December 1951) is a Northern Irish blues rock bass guitarist. He played with blues rock musician Rory Gallagher between 1970 and
1991, and then with Nine Below Zero until 2011.
</item 13>

<item 14>
Gulf Coast Film Festival
Established in 1999 the Gulf Coast Film Festival features independent films from local, regional and international artists in various categories ranging from
short films to documentaries.
</item 14>

<item 15>
The Great Lakes Group
The Great Lakes Group (GLG) is an American full-service marine-related transportation company headquartered in Cleveland, Ohio. The Great Lakes Group is the
parent Company to The Great Lakes Towing Company, Great Lakes Shipyard, Tugz International L.L.C., Puerto Rico Towing & Barge Co., Soo Linehandling Services,
Admiral Towing and Barge Company, and Wind Logistics, Inc.
</item 15>

<item 16>
Bowling for Soup
Burney and Chandler soon formed the Folkadots, while Wiseman formed Gary & the Wiseman. Burney and Chandler, along with Morrill, also formed the band Slaw.
Around this time, Reddick formed the band Terminal Seasons. Not too long after, Jaret Reddick and Lance Morrill formed coolfork!, which Chris Burney later
joined. The band was in full swing by 1993, playing such venues as the Refuge. A few months later, after forming a band called Rubberneck, the group took the
name Bowling for Soup (inspired by Bowling for Dollars) in 1994, and the band was officially formed in Wichita Falls on June 4, 1994 by Jaret Reddick (lead
vocals, guitar), Chris Burney (guitar, backing vocals), Erik Chandler (bass, backing vocals, acoustic guitar), and Lance Morrill (drums, percussion, backing
vocals). Morrill left the band in 1998 (on good terms) and was replaced by friend Gary Wiseman of Gary and the Wisemen. The band's name was derived from a
comedy act by Steve Martin.
</item 16>

<item 17>
Southern Yacht Club
The Southern Yacht Club is located in New Orleans, Louisiana's West End neighborhood, on the shores of Lake Pontchartrain. Established on July 21, 1849, it is
the second oldest yacht club in the United States and a founding member of the Gulf Yachting Association.
</item 17>

<item 18>
Jacksonville, Florida
Spain ceded Florida to the British in 1763 after the French and Indian War, and the British soon constructed the King's Road connecting St. Augustine to
Georgia. The road crossed the St. Johns River at a narrow point, which the Seminole called Wacca Pilatka and the British called the Cow Ford or Cowford; these
names ostensibly reflect the fact that cattle were brought across the river there. The British introduced the cultivation of sugar cane, indigo and fruits as
well the export of lumber. As a result, the northeastern Florida area prospered economically more than it had under the Spanish. Britain ceded control of the
territory back to Spain in 1783, after its defeat in the American Revolutionary War, and the settlement at the Cow Ford continued to grow. After Spain ceded the
Florida Territory to the United States in 1821, American settlers on the north side of the Cow Ford decided to plan a town, laying out the streets and plats.
They soon named the town Jacksonville, after Andrew Jackson. Led by Isaiah D. Hart, residents wrote a charter for a town government, which was approved by the
Florida Legislative Council on February 9, 1832.
</item 18>

<item 19>
That's All Right
Elvis Presley's version was recorded in July 1954. Its catalogue number was Sun 209. The label reads ``That's All Right ''(omitting`` Mama'' from the original
title), and names the performers as Elvis Presley, Scotty and Bill. Arthur Crudup was credited as the composer on the label of Presley's single, but even after
legal battles into the 1970s, was reportedly never paid royalties. An out - of - court settlement was supposed to pay Crudup an estimated $60,000 in back
royalties, but never materialized. Crudup had used lines in his song that had been present in earlier blues recordings, including Blind Lemon Jefferson's 1926
song ``That Black Snake Moan ''.
</item 19>

<item 20>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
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
Dead Horse Bay
Dead Horse Bay is a small water body off Barren Island, between the Gerritsen Inlet and Rockaway Inlet in the New York City borough of Brooklyn.
</item 22>

<item 23>
Milan, New Orleans
Milan is a neighborhood of the city of New Orleans, Louisiana, U.S.A. A sub-district of the Central City/Garden District Area, its boundaries as defined by the
City Planning Commission are: South Claiborne Avenue to the north, Toledano Street and Louisiana Avenue to the east, St. Charles Avenue to the south, and
Napoleon Avenue to the west.
</item 23>

<item 24>
Cedar Bayou
Cedar Bayou is a salt water channel on the Texas coast that separates San Jose Island from Matagorda Island. The pass serves as a water exchange between the
Gulf of Mexico and the San Antonio, Matagorda and Aransas Bay systems.
</item 24>

<item 25>
WRGV
WRGV (107.3 FM) is a radio station licensed to serve the community of Pensacola, Florida, United States. The station is currently owned by iHeartMedia, Inc. and
the broadcast license is held by Clear Channel Broadcasting Licenses, Inc. WRGV broadcasts an urban contemporary music format to the greater Pensacola, Florida,
and Mobile, Alabama, area. Its studios are located located inside the building of unrelated television station WKRG on Broadcast Drive in Mobile, and the
transmitter is near Robertsdale, Alabama.
</item 25>

<item 26>
Beyond Warped Live Music Series
Beyond Warped Live Music Series is a Dualdisc DVD/CD by the Huntington Beach, California punk rock band Guttermouth, released in 2005 by Immergent Records. The
DVD side of the disc contains a 9-song live performance by the band on the 2004 Warped Tour, filmed in high definition and mixed in 5.1 Dolby surround sound. It
also contains audio tracks of the studio album versions of each song from the setlist. The CD side of the disc contains the studio album versions of all 9 songs
from the setlist. Some of the songs are mistitled on the album sleeve and DVD menus.
</item 26>

<item 27>
Live at the Lighthouse (Elvin Jones album)
Live at the Lighthouse is a live album by jazz drummer Elvin Jones featuring performances recorded in 1972 at the Lighthouse Café in California, and released on
the Blue Note label. The album was originally released as a double LP and subsequently released on two CDs with additional material.
</item 27>

<item 28>
Phonograph record
Contrary to popular belief, if placed properly and prepared-for, drums could be effectively used and heard on even the earliest jazz and military band
recordings. The loudest instruments such as the drums and trumpets were positioned the farthest away from the collecting horn. Lillian Hardin Armstrong, a
member of King Oliver's Creole Jazz Band, which recorded at Gennett Records in 1923, remembered that at first Oliver and his young second trumpet, Louis
Armstrong, stood next to each other and Oliver's horn could not be heard. "They put Louis about fifteen feet over in the corner, looking all sad." For fading
instrumental parts in and out while recording, some performers were placed on a moveable platform, which could draw the performer(s) nearer or further away as
required.[citation needed]
</item 28>

<item 29>
Tijuana Jazz
Tijuana Jazz is an album by American jazz vibraphonist Gary McFarland and trumpeter Clark Terry featuring performances recorded in 1965 for the Impulse! label.
The album was also released in the UK on the HMV label as CLP3541.
</item 29>

<item 30>
Riding into the Sunset
Riding into the Sunset is a bronze sculpture by Electra Waggoner Biggs, depicting Will Rogers on his horse, Soapsuds. There are four castings, located in Fort
Worth, Texas, Claremore, Oklahoma, Lubbock, Texas, and Dallas, Texas.
</item 30>

<item 31>
WEBZ
WEBZ is a commercial Urban Adult Contemporary radio station located in Mexico Beach, Florida (Panama City metro). Owned by iHeartMedia, the station broadcasts
at 99.3 MHz. WEBZ airs an Urban Adult Contemporary format branded as "99-3 The Beat".
</item 31>

<item 32>
A Fistful of Alice
A Fistful of Alice is a live album by Alice Cooper. It was released in 1997, and was recorded the previous year at Sammy Hagar's Cabo Wabo club in Cabo San
Lucas, Mexico. Slash plays guitar for part of the album (returning the favor after Cooper guested on "The Garden from the 1991 Guns N' Roses album "Use Your
Illusion I") and Cooper says before the song "Desperado" that it was written about Jim Morrison, who died in 1971, the same year Cooper wrote the song. Also
featured in the album are Rob Zombie on vocals and Sammy Hagar on guitar. The only song from the show that has not been commercially released is the title track
from 1991's "Hey Stoopid". The last song, "Is Anyone Home?", is a studio recording recorded specifically for the album.
</item 32>

<item 33>
Hurricane Katrina
The storm originated over the Bahamas on August 23, 2005, from the merger of a tropical wave and the remnants of Tropical Depression Ten. Early on the following
day, the new tropical depression intensified into a tropical storm and headed generally westward toward Florida, strengthening into a hurricane only two hours
before making landfall at Hallandale Beach and Aventura on August 25. After very briefly weakening again to a tropical storm, Katrina emerged into the Gulf of
Mexico on August 26 and began to rapidly intensify. The storm strengthened into a Category 5 hurricane over the warm waters of the Gulf, but weakened before
making its second landfall as a Category 3 hurricane on August 29, over southeast Louisiana and Mississippi. As Katrina made landfall, its front right quadrant,
which held the strongest winds, slammed into Gulfport, Mississippi, devastating it.
</item 33>

<item 34>
Louisiana Purchase
In 1798, Spain revoked the treaty allowing American use of New Orleans, greatly upsetting Americans. In 1801, Spanish Governor Don Juan Manuel de Salcedo took
over from the Marquess of Casa Calvo, and restored the American right to deposit goods. However, in 1800 Spain had ceded the Louisiana territory back to France
as part of Napoleon's secret Third Treaty of San Ildefonso. The territory nominally remained under Spanish control, until a transfer of power to France on 30
November 1803, just three weeks before the formal cession of the territory to the United States on 20 December 1803. A further ceremony was held in St. Louis a
few months later partially due to winter conditions impeding the arrival of news, Upper Louisiana, regarding the New Orleans formalities. The 9 -- 10 March 1804
event is remembered as Three Flags Day.
</item 34>

<item 35>
Houston
The racial makeup of the city was 49.3% White, 25.3% African American, 5.3% Asian, 0.7% American Indian, 0.1% Pacific Islander, 16.5% from some other race, and
3.1% from two or more races. In addition, Hispanics made up 37.4% of Houston's population while non-Hispanic whites made up 30.8%, down from 62.4% in 1970.
</item 35>

<item 36>
Kuramo Beach
Kuramo Beach is a sandy beach in Lagos, Nigeria, located at the south side of Victoria Island, just east of Bar Beach and south of the Kuramo Waters lagoon. It
was the location of numerous illegal shanties and cabins, some of them being used for music entertainment, bars and prostitution. In August 2012, a surge of the
Atlantic Ocean hit Kuramo Beach, destroying some of these shacks and killing 16 people. The next day government authorities evacuated the area, demolished the
remaining shacks and began to refill the sand.
</item 36>

<item 37>
Vince Herman
Vince Herman is a guitarist and singer and songwriter best known for being one of the founding members of Leftover Salmon. Leftover Salmon started in 1989 as
somewhat of a melding of the Left Hand String Band and the Salmonheads, and became more and more popular over the sixteen years that followed. The band decided
to go their separate ways in 2005, but still play together (billed as Leftover Salmon) on occasion. Since the hiatus, Herman formed a new band named Great
American Taxi, who released their debut album in 2007. GAT toured extensively and garnered a following, with hijinx such as joining Peter Rowan on stage,
playing a Ficus tree for Moonalice. Often when finishing the first jam of the night he tells the crowd "I feel a hell of a lot more like I do now than I did a
few minutes ago". Vince toured with GAT until the Leftover Salmon tours called Vince away in 2013. Rumor has it you can find him playing in Oregon these days.
Great American Taxi is an ever evolving band with the likes of Todd Snider and Tim Carbone taking the stage since Vince's departure.
</item 37>

<item 38>
Guitar Moods
Guitar Moods is an album by American jazz guitarist Mundell Lowe featuring tracks recorded in 1956 for the Riverside label.
</item 38>

<item 39>
State Line Mob
The State Line Mob was an association of criminal elements that operated in the 1950s and 1960s at the Mississippi–Tennessee state line in Alcorn County,
Mississippi, and McNairy County, Tennessee, along U.S. Route 45. The State Line Mob was involved in bootlegging, gambling, prostitution, tourist fleecing,
robbery, and murder. A few of the members were from Phenix City, Alabama, having been displaced from that town when martial law was declared by the Governor and
the Alabama National Guard attempted to clean the town up.
</item 39>

<item 40>
The Houston Kid
The Houston Kid is the 10th album by American country music singer Rodney Crowell. It was released through Sugar Hill in 2001. The album includes the single "I
Walk the Line Revisited", recorded in collaboration with Johnny Cash, which peaked at number 61 on the Hot Country Songs charts in late 1998.
</item 40>

<item 41>
Thinking of Home
Thinking of Home is an album by jazz saxophonist Hank Mobley recorded on July 31, 1970 but not released by the Blue Note label until 1980. It features
performances by Mobley with Woody Shaw, Cedar Walton, Eddie Diehl, Mickey Bass, and Leroy Williams and was Mobley's final recordings for Blue Note, and his 26th
album on the label.
</item 41>

<item 42>
Lee Eddy
Lee Eddy is an American stage actress, comedian and writer. She was born in Shreveport, Louisiana where as a child she was a member of The Peter Pan Players.
Eddy has appeared in the one-woman show "LadeeLeroy". Eddy regularly performs in Austin, Texas with the Salvage Vanguard Theater. She was well-reviewed when she
appeared in an annual production of "The Santaland Diaries".
</item 42>

<item 43>
Mother-in-Law Lounge
The Mother-in-Law Lounge is a live music venue, pub and a shrine in New Orleans, Louisiana dedicated to the memory of rhythm and blues singer, Ernie K-Doe. It
is at the downtown river corner of Claiborne Avenue and Columbus Street in the 7th Ward of New Orleans. The exterior of the building is decorated with colorful
murals depicting K-Doe and other prominent figures in New Orleans music, especially people who collaborated with K-Doe.
</item 43>

<item 44>
Unmistakably Lou
Unmistakably Lou is an album by American R&B singer Lou Rawls, released in 1977 on the Philadelphia International Records label. It was Rawls' second PIR album
and performed respectably (#14 R&B and #41 pop), although its sales fell well short of his 1976 PIR debut "All Things in Time". Only one single, "See You When I
Git There", was released from the album in the US; alongside "You'll Never Find Another Love Like Mine" and "Lady Love", it remains one of Rawls' best-known PIR
songs. Like its predecessor, "Unmistakably Lou" is a well-regarded album for its mix of high-quality Philadelphia soul songs and other more jazz-influenced
tracks (atypical and distinctive for a PIR production). Rawls won the Grammy Award for Best Male R&B Vocal Performance for the album in 1978.
</item 44>

<item 45>
Lots More Blues, Rags and Hollers
Lots More Blues, Rags and Hollers is an album by the blues trio Koerner, Ray & Glover, released in 1964.
</item 45>

<item 46>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 46>

<item 47>
Live in Oklahoma 1976
Live in Oklahoma 1976 is a live album by the American Funk band Bootsy's Rubber Band. The album was released in 2001 and represents a collaborative effort
between the Funk To The Max label, based in the Netherlands, and Bootzilla Records in the U.S.. The performance was recorded while Bootsy's Rubber Band was the
support act (along with Sly and the Family Stone) for headliners Parliament-Funkadelic.
</item 47>

<item 48>
WGLF
WGLF (104.1 FM) is a classic hits radio station in the Tallahassee, Florida, market owned by Cumulus Licensing LLC. Its studios are located in the westside of
Tallahassee and its transmitter is based east of the city near Lloyd, Florida.
</item 48>

<item 49>
Smokey and the Bandit
Legendary five - string banjo player Bobby Thompson is also heard prominently towards the end of`` East Bound and Down.'' The soundtrack album was released in
1977 on vinyl, cassette and 8 - track through MCA Records.
</item 49>

<item 50>
Big Blue Note
"Big Blue Note" is a song co-written and recorded by American country music artist Toby Keith. It was released in September 2005 as the third and final single
from Keith's album "Honkytonk University". It peaked at number 5 on the United States country charts. Partway through the single's release, DreamWorks Records
closed its country division, so Keith promoted the album via his own label, Show Dog Nashville. Keith wrote the song with Scotty Emerick.
</item 50>

<item 51>
John Mayer
Around this time Mayer announced that he was "closing up shop on acoustic sensitivity".  In the spring of 2005, Mayer formed the John Mayer Trio with bassist
Pino Palladino and drummer Steve Jordan, both of whom he had met through studio sessions. The trio combined blues and rock music. In October 2005 they opened
for the Rolling Stones and that November released a live album called Try! The band took a break in mid-2006.
</item 51>

<item 52>
Koerner, Ray & Glover
Koerner, Ray & Glover was a loose-knit group of three blues musicians from Minneapolis, Minnesota: "Spider" John Koerner on guitar and vocals, Dave "Snaker" Ray
on guitar and vocals, and Tony "Little Sun" Glover on harmonica. They were notable figures of the revival of folk music and blues in the 1960s.
</item 52>

<item 53>
Mississippi River
The Mississippi River has the world's fourth - largest drainage basin (``watershed ''or`` catchment''). The basin covers more than 1,245,000 square miles
(3,220,000 km), including all or parts of 31 U.S. states and two Canadian provinces. The drainage basin empties into the Gulf of Mexico, part of the Atlantic
Ocean. The total catchment of the Mississippi River covers nearly 40% of the landmass of the continental United States. The highest point within the watershed
is also the highest point of the Rocky Mountains, Mount Elbert at 14,440 feet (4,400 m).
</item 53>

<item 54>
Lake Ray Hubbard Transit Center
Lake Ray Hubbard Transit Center is a small bus-only station located on Duck Creek Dr. west of Broadway (Belt Line Rd.) in Garland, Texas (U.S.A.). It is owned
and operated by Dallas Area Rapid Transit, whose buses mostly serve Lake Ray Hubbard as well as South Garland Transit Center and Downtown Garland Station
</item 54>

<item 55>
Montevideo
In Montevideo, as throughout the Rio de Plata region, the most popular forms of music are tango, milonga and vals criollo. Many notable songs originated in
Montevideo including "El Tango supremo", La Cumparsita", La Milonga", "La Puñalada" and "Desde el Alma", composed by notable Montevideo musicians such as
Gerardo Matos Rodríguez, Pintín Castellanos and Rosita Melo. Tango is deeply ingrained in the cultural life of the city and is the theme for many of the bars
and restaurants in the city. Fun Fun' Bar, established in 1935, is one of the most important places for tango in Uruguay as is El Farolito, located in the old
part of the city and Joventango, Café Las Musas, Garufa and Vieja Viola. The city is also home to the Montevideo Jazz Festival and has the Bancaria Jazz Club
bar catering for jazz enthusiasts.
</item 55>

<item 56>
Mexico Beach, Florida
Mexico Beach is a city in Bay County, Florida, United States. It is located southeast of Panama City. The population was 1,072 at the 2010 census. The community
was extensively damaged by Hurricane Michael on October 10, 2018. The Federal Emergency Management Agency (FEMA) declared the community "wiped out" in the
aftermath of the hurricane's devastating impact.
</item 56>

<item 57>
Mamie Smith
On February 14, 1920, Smith recorded "That Thing Called Love" and "You Can't Keep a Good Man Down" for Okeh Records, in New York City, after African-American
songwriter and bandleader Perry Bradford persuaded Fred Hagar to break the color barrier in black music recording. Okeh records would go on to record many
iconic songs by black musicians. Although this was the first recording by a black blues singer, the backing musicians were all white. Hagar had received threats
from Northern and Southern pressure groups saying they would boycott the company if he recorded a black singer. Despite these threats the record was a
commercial success and opened the door for more black musicians to record.
</item 57>

<item 58>
Guild Guitar Company
The Guild Guitar Company is a United States-based guitar manufacturer founded in 1952 by Alfred Dronge, a guitarist and music-store owner, and George Mann, a
former executive with the Epiphone Guitar Company. The brand name currently exists as a brand under Córdoba Music Group.
</item 58>

<item 59>
Gulf of Mexico
The Gulf of Mexico (Spanish: Golfo de México) is an ocean basin and a marginal sea of the Atlantic Ocean,  largely surrounded by the North American continent.
It is bounded on the northeast, north and northwest by the Gulf Coast of the United States, on the southwest and south by Mexico, and on the southeast by Cuba.
The U.S. states of Texas, Louisiana, Mississippi, Alabama, and Florida border the Gulf on the north, which are often referred to as the "Third Coast", in
comparison with the U.S. Atlantic and Pacific coasts.
</item 59>

<item 60>
Blues for We
Blues for We is the third album by American blues guitarist Mel Brown (guitarist) recorded in 1969 for the Impulse! label.
</item 60>

<item 61>
Joey (Concrete Blonde song)
``Joey ''is the ninth track from Concrete Blonde's third and most successful album Bloodletting. The song was released in 1990 and was written and sung by
Johnette Napolitano. One interpretation is that the song is about a photographer (Joey Mas) who is in love with alcohol. Napolitano mentioned in her book Rough
Mix that the song was written about her relationship with Marc Moreland of the band Wall of Voodoo (who would eventually die of kidney failure following a liver
transplant). The song was written in a cab on the way to a photo studio in Philadelphia; it was the last vocal recorded on the album due to Napolitano's
reluctance to record the lyrics, which were hard for her to deal with.
</item 61>

<item 62>
More Blues and the Abstract Truth
More Blues and the Abstract Truth is an album by American jazz composer, conductor and arranger Oliver Nelson featuring performances recorded in 1964 for the
Impulse! label.
</item 62>

<item 63>
WGSX
WGSX (104.3 FM) is a radio station licensed to Lynn Haven, Florida, United States. The station serves the Panama City area. The station is owned by Horizon
Broadcasting Company, Inc.
</item 63>

<item 64>
Barguelonne
The Barguelonne () is a long river in the Lot, Tarn-et-Garonne and Lot-et-Garonne "départements", southwestern France. Its source is near Terry, a hamlet in
Pern. It flows generally southwest. It is a right tributary of the Garonne into which it flows between Golfech and Lamagistère.
</item 64>

<item 65>
Anahuac National Wildlife Refuge
The Anahuac National Wildlife Refuge (NWR) is a wildlife conservation area along the coast of Texas (USA), west of the town of High Island, Texas. It borders
East Bay, part of the Galveston Bay complex, behind Bolivar Peninsula at the Gulf of Mexico.
</item 65>

<item 66>
Río Rico, Tamaulipas
Río Rico is a town located along the Rio Grande river in the Mexican state of Tamaulipas. It is notable for its partial occupation of the Horcón Tract, a piece
of land ceded by the United States to Mexico in 1977 under the terms of the Boundary Treaty of 1970.
</item 66>

<item 67>
Wassaw Sound
Wassaw Sound is a bay of the Atlantic Ocean on the coast of Georgia, United States near Savannah at the mouth of the Wilmington River.
</item 67>

<item 68>
Live from Austin, TX (Eric Johnson album)
Live from Austin, TX is Eric Johnson's first live album, released in November 2005. The album showcases Johnson's seminal 1988 performance at "Austin City
Limits". The performance includes a number of songs from "Ah Via Musicom", the album that a few years later would launch Johnson to fame as well as a pair of
Jimi Hendrix covers.
</item 68>

<item 69>
El Gallito Airstrip
El Gallito Airstrip is a privately owned public-use dirt airstrip at Hotel Serenidad, located 2 miles south of Mulegé, Municipality of Mulegé, Baja California
Sur, Mexico, just on the Gulf of California coast. The airstrip is used solely for general aviation purposes.
</item 69>

<item 70>
Little Lake City, Florida
Little Lake City is an unincorporated community in Gilchrist County, Florida, United States. It is located on the Suwannee River, approximately northwest of
Bell.
</item 70>

<item 71>
Irish Channel, New Orleans
Irish Channel (French: "Manche irlandaise", Irish: "Cainéal na hÉireann") is a neighborhood of the city of New Orleans. A subdistrict of the Central City/Garden
District Area, its boundaries as defined by the New Orleans City Planning Commission are: Magazine Street to the north, First Street to the east, the
Mississippi River to the south and Toledano Street to the west.
</item 71>

<item 72>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 72>

<item 73>
Larry Richardson
Larry Richardson (August 9, 1927- June 17, 2007) was an American bluegrass and old time banjoist and guitarist from Galax, Virginia. He is known for his work
with the Lonesome Pine Fiddlers, Bill Monroe and His Bluegrass Boys, and the Blue Ridge Boys.
</item 73>

<item 74>
Dry Tortugas
The Dry Tortugas are a small group of islands, located in the Gulf of Mexico at the end of the Florida Keys, United States, about west of Key West, and west of
the Marquesas Keys, the closest islands. Still farther west is the Tortugas Bank, which is submerged. The first Europeans to discover the islands were the
Spanish in 1513, led by explorer Juan Ponce de León. The archipelago's name derives from the lack of fresh water springs, and the presence of turtles. They are
an unincorporated area of Monroe County, Florida, and belong to the Lower Keys Census County Division. With their surrounding waters, they constitute the Dry
Tortugas National Park.
</item 74>

<item 75>
The Music Never Stopped: Roots of the Grateful Dead
The Music Never Stopped: Roots of the Grateful Dead is a 1995 compilation album of songs, performed by the original artists, that the American rock group the
Grateful Dead covered and performed live throughout their career. Several of the tracks on this album can be found on no other compact disc, including "Rain and
Snow" as performed by Obray Ramsey and "Big Railroad Blues" by Cannon's Jug Stompers. The eclectic nature of the Grateful Dead's music is highlighted on this
album with the inclusion of songs from such diverse genres as folk ("Morning Dew", "Goin' Down This Road Feelin' Bad"), the blues ("The Red Rooster", "Turn On
Your Love Light"), country ("Mama Tried", "El Paso"), gospel ("Samson & Delilah"), and straight out rock and roll ("The Promised Land", "Not Fade Away").
</item 75>

<item 76>
Little Green (song)
"Little Green" is a song composed and performed by Joni Mitchell. It is the third track on her 1971 album "Blue".
</item 76>

<item 77>
Live at Memory Lane
Live at Memory Lane is a live album by jazz cornetist Nat Adderley released on the Atlantic label featuring performances by Adderley's Quintet with Joe
Henderson, Joe Zawinul, Victor Gaskin, and Roy McCurdy.
</item 77>

<item 78>
Port-au-Prince
The city of Port - au - Prince is on the Gulf of Gonâve: the bay on which the city lies, which acts as a natural harbor, has sustained economic activity since
the civilizations of the Arawaks. It was first incorporated under French colonial rule in 1749. The city's layout is similar to that of an amphitheatre;
commercial districts are near the water, while residential neighborhoods are located on the hills above. Its population is difficult to ascertain due to the
rapid growth of slums in the hillsides above the city; however, recent estimates place the metropolitan area's population at around 3.7 million, nearly half of
the country's national population. The city was catastrophically affected by a devastating earthquake in 2010, with large numbers of structures damaged or
destroyed. Haiti's government estimated the death toll to be 230,000.
</item 78>

<item 79>
Mississippi
Mississippi ( (listen)) is a state located in the southeastern region of the United States. Mississippi is the 32nd largest and 34th-most populous of the 50
United States. Mississippi is bordered to north by Tennessee, to the east by Alabama, to the south by the Gulf of Mexico, to the southwest by Louisiana, and to
the northwest by Arkansas.  Mississippi's western boundary is largely defined by the Mississippi River.  Jackson is both the state's capital and largest city.
Greater Jackson, with an estimated population of 580,166 in 2018, is the most populous metropolitan area in Mississippi and the 95th-most populous in the United
States.
</item 79>

<item 80>
My Toot Toot
``My Toot Toot ''also popularly known as`` Do n't Mess with My Toot Toot'' or ``(Do n't Mess with) My Toot Toot ''is a song written by Sidney Simien and
performed by him under his stage name Rockin 'Sidney. Simien wrote the song and released it on the Maison de Soul Records label in Ville Platte, Louisiana. In
October 1984, he included the tune on his third album, My Zydeco Shoes Got the Zydeco Blues, recording the entire album at his home studio in Lake Charles and
playing all the instruments himself.
</item 80>

<item 81>
L.A. Guns
L.A. Guns are an American hard rock band from Los Angeles, California, formed in 1983. As of 2017, the lineup consists of Phil Lewis (lead vocals, rhythm
guitar), Tracii Guns (guitar), Michael Grant (guitar), Johnny Martin (bass, backing vocals) and Shane Fitzgibbon (drums). The first incarnation of the group was
formed by Tracii Guns in 1983 and merged with fellow Los Angeles group Hollywood Rose to form Guns N 'Roses in 1984. In 1985, the group was reformed by Guns and
singer Paul Black adding Mick Cripps and Nickey Alexander. Black would soon be replaced by former Girl singer Phil Lewis while former Faster Pussycat bassist
Kelly Nickels was added to the group. Later, Alexander would be replaced by former W.A.S.P. drummer Steve Riley with this being known as the ``classic lineup
''of L.A. Guns. They achieved moderate chart success in the late 1980s and early 1990s. However, the group went through numerous lineup changes (with Riley
being the most consistent member) and failed to regain mainstream attention.
</item 81>

<item 82>
Blumenthal, Texas
Blumenthal is an unincorporated farming and ranching community on the Pedernales River in Gillespie County, in the U.S. state of Texas. It is located halfway
between Fredericksburg and Stonewall on U.S. Highway 290, approximately at the intersection of Jung Lane. The community was believed to have been settled about
1900, and reached its peak population of twenty-five in 1945.
</item 82>

<item 83>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 83>

<item 84>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 84>

<item 85>
Sco-Mule
Sco-Mule is a live album by the American rock band Gov't Mule featuring jazz guitarist John Scofield, recorded at two 1999 shows in Atlanta, Georgia, with the
band's original members Warren Haynes, Allen Woody, and Matt Abts.
</item 85>

<item 86>
Tex Beneke
Gordon Lee "Tex" Beneke (February 12, 1914 – May 30, 2000) was an American saxophonist, singer, and bandleader. His career is a history of associations with
bandleader Glenn Miller and former musicians and singers who worked with Miller. His band is also associated with the careers of Eydie Gormé, Henry Mancini and
Ronnie Deauville. Beneke also solos on the recording the Glenn Miller Orchestra made of their popular song "In The Mood" and sings on another popular Glenn
Miller recording, "Chattanooga Choo Choo". Jazz critic Will Friedwald considers Beneke to be one of the major blues singers who sang with the big bands of the
early 1940s.
</item 86>

<item 87>
Billy Hill (band)
Billy Hill was an American country music group founded by singer/songwriter/guitarists Dennis Robbins, Bob DiPiero and John Scott Sherrill, along with Reno
Kling (bass guitar) and Martin Parker (drums). Before the group's foundation, Robbins had been a member of The Rockets (later The Detroit Wheels), and Kling
played bass for Steve Earle. Sherrill and Robbins alternated as lead vocalists, but credited the frontman role to a fictional character named Billy Hill and
wrote a biography on the character.
</item 87>

<item 88>
Study in Brown
Study in Brown (EmArcy Records, 1955) is a Clifford Brown and Max Roach album. The album consists predominantly of originals by members of the band. The songs
"Lands End", by tenor saxophonist Harold Land, and "Sandu", by Brown, have gone on to become jazz standards. The song "George's Dilemma" is also known as "Ulcer
Department". Brown's solo on "Cherokee" is among the most acclaimed solos in jazz.
</item 88>

<item 89>
Let the Jukebox Keep On Playing
"Let the Jukebox Keep On Playing" is a 1955 country song written by Carl Perkins. It was released on October 22, 1955 by Sun Records as a 78 and 45 single, 224,
b/w "Gone, Gone, Gone". The song was a follow-up to "Turn Around", released on Flip.
</item 89>

<item 90>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf of Mexico basin is roughly oval and is approximately 810
nautical miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida
Straits between the U.S. and Cuba, and with the Caribbean Sea (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and
Cuba. With the narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km
(615,000 sq mi). Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion
Imperial gallons, 660 quadrillion US gallons, 2.5 million km or 600,000 cu mi). The Gulf of Mexico is one of the most important offshore petroleum production
regions in the world, comprising one - sixth of the United States' total production.
</item 90>

<item 91>
Trammels, Missouri City, Texas
Trammels was an unincorporated area near State Highway 6 in eastern Fort Bend County. The one-time community was annexed by the municipality of Missouri City, a
Houston suburb. Trammels was located fourteen miles northeast of Richmond at the junction of a graded and drained road and Texas State Highway 6.
</item 91>

<item 92>
WaterColor, Florida
WaterColor is an unincorporated master-planned community located in Seagrove Beach on the Northwest Gulf Coast of Florida, United States near Destin. This
Southern resort and residential community was planned by Cooper, Robertson & Partners, under the direction of The St. Joe Company. The St. Joe Company has owned
the land since 1927. WaterColor is located in Walton County.
</item 92>

<item 93>
Breakwater Cat
Breakwater Cat is the tenth album by American singer Thelma Houston, released in 1980 on RCA Records. The 12" single "Suspicious Minds" became a popular club
hit. "Breakwater Cat" contains five songs written by Jimmy Webb, who was also the executive producer of the album.
</item 93>

<item 94>
Here Come the Girls (song)
"Here Come the Girls" is a song written by Allen Toussaint and originally recorded by Ernie K-Doe and released in 1970. It failed to chart at that time.
</item 94>

<item 95>
Ton Masseurs
Ton Masseurs (born 7 December 1947, in Kaatsheuvel, the Netherlands) is a Dutch guitarist noted as one of the first pedal steel guitar players in Europe. He was
the lead guitar/steel guitar player, and a founding member, of the Dutch Country and Western band The Tumbleweeds, who had a number one hit with their version
of the Merle Haggard song "Somewhere Between" (1975). Masseurs was the band's musical leader and producer.
</item 95>

<item 96>
Plenty, Plenty Soul
Plenty, Plenty Soul is an album by American jazz vibraphonist Milt Jackson featuring performances recorded in 1957 and released on the Atlantic label.
</item 96>

<item 97>
Live and Beyond
Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on
bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain"
written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
</item 97>

<item 98>
Victoria, Texas
Victoria is located 30 miles inland from the Gulf of Mexico. It is a regional hub for a seven - county area known as the ``Golden Crescent '', and serves a
retail trade area of over 250,000 people. Victoria is known as`` The Crossroads'' because of its location within a two - hour drive of Corpus Christi, Houston,
San Antonio, and Austin.
</item 98>

<item 99>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 99>

<item 100>
End of the Line (Traveling Wilburys song)
``End of the Line ''is the last track from the Traveling Wilburys' first album, Volume 1, released in 1988. It was also issued as the band's second single, in
January 1989. The song's riding - on - the - rails rhythm suggests its theme and the on - the - move nature of the group. It features all the Wilburys
(excluding Bob Dylan, who was on tour at the time) as lead singers; George Harrison, Jeff Lynne and Roy Orbison sing the choruses in turn, while Tom Petty sings
the verses. The song was mainly written by Harrison and was assigned to his publishing company. In keeping with the collaborative concept behind the Wilburys
project, however, all five members received a songwriting credit.
</item 100>
=== END ITEM id=dd00edd3f8e8ad82 ===

=== ITEM id=dcb8916ed926edeb ===
Gold sentences and facts:
Sentence 0: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 0.0: Sony Music Entertainment Inc. is also known as Sony Music or SME.
  Fact 0.1: Sony Music Entertainment Inc. is an American music corporation.
  Fact 0.2: Sony Music Entertainment Inc. is managed and operated by Sony Corporation of America (SCA).
  Fact 0.3: Sony Corporation of America (SCA) is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 0.4: The enterprise was first founded in 1929 as American Record Corporation (ARC).
  Fact 0.5: In 1938 the enterprise was renamed Columbia Recording Corporation.
  Fact 0.6: The 1938 renaming followed ARC's acquisition by CBS.
  Fact 0.7: In 1966 the company was reorganized to become CBS Records.
  Fact 0.8: In 1987 Sony Corporation of Japan bought the company.
  Fact 0.9: In 1991 Sony Corporation of Japan renamed the company SME.
  Fact 0.10: Sony Music Entertainment is the world's second largest recorded music company.
  Fact 0.11: Universal Music Group is the world's largest recorded music company.
Sentence 1: Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail. Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for bicycle infrastructure and programming in Los Angeles County.[citation needed]
  Fact 1.0: Santa Monica has a bike action plan.
  Fact 1.1: Santa Monica recently launched a bicycle sharing system in November 2015.
  Fact 1.2: The Marvin Braude Bike Trail traverses Santa Monica.
  Fact 1.3: Santa Monica has received the Bicycle Friendly Community Award from the League of American Bicyclists.
  Fact 1.4: Santa Monica received the Bronze level of the Bicycle Friendly Community Award in 2009.
  Fact 1.5: Santa Monica received the Silver level of the Bicycle Friendly Community Award in 2013.
  Fact 1.6: Santa Monica Spoke is a local bicycle advocacy organization.
  Fact 1.7: Santa Monica Spoke is a local chapter of the Los Angeles County Bicycle Coalition.
  Fact 1.8: Santa Monica is thought to be one of the leaders for bicycle infrastructure and programming in Los Angeles County.
Sentence 2: Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without any variation.
  Fact 2.0: Four songs were included as bonus tracks to the single release of 'Vilaiyaadu Mankatha'.
  Fact 2.1: All four songs were part of earlier soundtracks by Yuvan Shankar Raja.
  Fact 2.2: All four songs were marketed by Sony Music Entertainment.
  Fact 2.3: 'Dia Dia Dole' was performed by Suchitra for the film 'Avan Ivan'.
  Fact 2.4: 'Goa' is from the same-titled film and features vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy.
  Fact 2.5: 'Yogi Yogi Thaan' is from 'Yogi' and is sung by Blaaze and Neha Bhasin.
  Fact 2.6: The title track of 'Theeradha Vilaiyattu Pillai' is rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith.
  Fact 2.7: The four songs were added in their original composition without any variation.
Sentence 3: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 3.0: The Right Stuff Records is a reissue record label.
  Fact 3.1: The Right Stuff Records was part of EMI.
  Fact 3.2: EMI is now owned by Universal Music Group.
  Fact 3.3: The Right Stuff Records is based out of Santa Monica, California.

Retrieved items:
<item 1>
Vijayawada
Vijayawada is a city in the Andhra Pradesh Capital Region, on the banks of River Krishna in Krishna district of the Indian state of Andhra Pradesh. The city is
the third most densely populated in the urban population of built - up areas in the world. Vijayawada is classified as a Y - grade city as per the Sixth Central
Pay Commission. Vijayawada is the commercial headquarters of Andhra Pradesh. It was recognised as a ``Global City of the Future ''by McKinsey Quarterly, which
expected an increase to GDP of $17 billion by 2025.
</item 1>

<item 2>
Vilaiyaadu Mankatha
Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and
were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film
featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the
title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without
any variation.
</item 2>

<item 3>
Kathmandu
Kathmandu(/ˌkɑːtmɑːnˈduː/; Nepali pronunciation: [kɑʈʰmɑɳɖu]) is the capital and largest municipality of Nepal. It also hosts the headquarters of the South
Asian Association for Regional Cooperation (SAARC). It is the only city of Nepal with the administrative status of Mahanagar (Metropolitan City), as compared to
Upa-Mahanagar (Sub-Metropolitan City) or Nagar (City). Kathmandu is the core of Nepal's largest urban agglomeration located in the Kathmandu Valley consisting
of Lalitpur, Kirtipur, Madhyapur Thimi, Bhaktapur and a number of smaller communities. Kathmandu is also known informally as "KTM" or the "tri-city". According
to the 2011 census, Kathmandu Metropolitan City has a population of 975,453 and measures 49.45 km2 (19.09 sq mi).
</item 3>

<item 4>
Cannondale Bicycle Corporation
The Cannondale Bicycle Corporation is an American division of Canadian conglomerate Dorel Industries that supplies bicycles. It is headquartered in Wilton,
Connecticut with manufacturing and assembly facilities in China.
</item 4>

<item 5>
Avani, Kolar
Avani is a small village in Mulabaagilu taluk, Kolara district in Karnataka, India, about ten miles from Kolar Gold Fields. The village is located at 32 km from
Kolara, the district centre and 13 km from Mulabaagilu, the Taluk headquarters. It is a popular location for rock climbing.
</item 5>

<item 6>
Ranipet
Ranipet also known as Ranipettai (lit. Queen's colony) is a suburb town and industrial hub of Vellore city in the state of Tamil Nadu in southern India. It is a
medium-sized community located about 20 kilometers from the Vellore city center (from Vellore Fort) and also Ranipet is a part of vellore metropolitan area and
100 kilometers from Chennai, the fourth largest urban area in India. It is a major industrial town located on NH 4 Chennai-Bangalore highway.
</item 6>

<item 7>
Santa Monica, California
Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail.
Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy
organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for
bicycle infrastructure and programming in Los Angeles County.[citation needed]
</item 7>

<item 8>
Kuthenkully
Kuthenkully or Kuthenkuli is a village in Tamil Nadu, India. It is in the Radhapuram taluk of Tirunelveli district. It gets its name from "kuthen" which means
the Hindu god Shiva who does "kazhi nadanam" or cosmic dance.
</item 8>

<item 9>
Kokkuthoduvai
Kokkuthoduvai or Kokkuththoduvai (pronounced Kokkuth-thodu-vai) is a Town in the Mullaitivu District, Sri Lanka. Some say it translates to
'a-place-where-you-can-touch-the-Egret'. It is located about 30 km South-east of the District capital Mullaitivu. It is a coastal town, located next to Kokkilai
lagoon.
</item 9>

<item 10>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 10>
=== END ITEM id=dcb8916ed926edeb ===
