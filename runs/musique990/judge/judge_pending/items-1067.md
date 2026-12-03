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

This file has 5 items.

=== ITEM id=7e00ad6c5b0b64e3 ===
Gold sentences and facts:
Sentence 0: The NFL does not pay the halftime show performers an appearance fee, though it covers all expenses for the performers and their entourage of band members management, technical crew, security personnel, family, and friends. Super Bowl XXVII halftime show with Michael Jackson provided an exception, as the NFL and Frito - Lay agreed to make a donation and provide commercial time for Jackson's Heal the World Foundation. According to Nielsen SoundScan data, the halftime performers regularly experience significant spikes in weekly album sales and paid digital downloads due to the exposure. For Super Bowl XLIX, it was reported by the Wall Street Journal that league officials asked representatives of potential acts if they would be willing to provide financial compensation to the NFL in exchange for their appearance, in the form of either an up - front fee, or a cut of revenue from concert performances made after the Super Bowl. While these reports were denied by an NFL spokeswoman, the request had, according to the Journal, received a ``chilly ''response from those involved.
  Fact 0.0: The NFL does not pay halftime show performers an appearance fee.
  Fact 0.1: The NFL covers all expenses for halftime show performers and their entourage of band members, management, technical crew, security personnel, family, and friends.
  Fact 0.2: The Super Bowl XXVII halftime show with Michael Jackson was an exception.
  Fact 0.3: In the Super Bowl XXVII exception, the NFL and Frito-Lay agreed to make a donation and provide commercial time for Jackson's Heal the World Foundation.
  Fact 0.4: According to Nielsen SoundScan data, halftime performers regularly experience significant spikes in weekly album sales.
  Fact 0.5: According to Nielsen SoundScan data, halftime performers regularly experience significant spikes in paid digital downloads.
  Fact 0.6: For Super Bowl XLIX, the Wall Street Journal reported that league officials asked representatives of potential acts if they would provide financial compensation to the NFL.
  Fact 0.7: The requested compensation could take the form of an up-front fee or a cut of revenue from concert performances made after the Super Bowl.
  Fact 0.8: An NFL spokeswoman denied these reports.
  Fact 0.9: According to the Journal, the request received a 'chilly' response from those involved.
Sentence 1: NFL is a 1989 football video game, developed by Atlus and published by LJN exclusively for the Nintendo Entertainment System.
  Fact 1.0: NFL is a 1989 football video game.
  Fact 1.1: NFL was developed by Atlus.
  Fact 1.2: NFL was published by LJN.
  Fact 1.3: NFL was published exclusively for the Nintendo Entertainment System.
Sentence 2: To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on 16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
  Fact 2.0: NEC Home Electronics launched the PC Engine in 1987 to compete with the popular Family Computer in Japan.
  Fact 2.1: Sega Enterprises followed suit with the Mega Drive in 1988.
  Fact 2.2: The PC Engine and the Mega Drive were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively.
  Fact 2.3: The PC Engine and the Mega Drive were both built on 16-bit architectures.
  Fact 2.4: The PC Engine and the Mega Drive both offered improved graphics and sound over the 8-bit NES.
  Fact 2.5: It took several years for Sega's system to become successful.
  Fact 2.6: Nintendo executives were in no rush to design a new system.
  Fact 2.7: Nintendo executives reconsidered when they began to see their dominance in the market slipping.
Sentence 3: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console that was developed and manufactured by Nintendo. It was initially released in Japan as the Family Computer (Japanese: ファミリーコンピュータ, Hepburn: Famirī Konpyūta?) (also known by the portmanteau abbreviation Famicom (ファミコン, Famikon?) and abbreviated as FC) on July 15, 1983, and was later released in North America during 1985, in Europe during 1986, and Australia in 1987. In South Korea, it was known as the Hyundai Comboy (현대 컴보이 Hyeondae Keomboi) and was distributed by SK Hynix which then was known as Hyundai Electronics. It was succeeded by the Super Nintendo Entertainment System.
  Fact 3.0: The Nintendo Entertainment System (also abbreviated as NES) is an 8-bit home video game console.
  Fact 3.1: The Nintendo Entertainment System was developed and manufactured by Nintendo.
  Fact 3.2: The Nintendo Entertainment System was initially released in Japan as the Family Computer (also known as Famicom, abbreviated FC) on July 15, 1983.
  Fact 3.3: The Nintendo Entertainment System was later released in North America during 1985.
  Fact 3.4: The Nintendo Entertainment System was released in Europe during 1986.
  Fact 3.5: The Nintendo Entertainment System was released in Australia in 1987.
  Fact 3.6: In South Korea, the Nintendo Entertainment System was known as the Hyundai Comboy (현대 컴보이).
  Fact 3.7: In South Korea, the Hyundai Comboy was distributed by SK Hynix, which was then known as Hyundai Electronics.
  Fact 3.8: The Nintendo Entertainment System was succeeded by the Super Nintendo Entertainment System.

Retrieved items:
<item 1>
Super Bowl
Super Bowl The generic Super Bowl logo used since Super Bowl XLV in 2011, showcasing the Vince Lombardi Trophy. First played January 15, 1967; 51 years ago
(1967 - 01 - 15) Trophy Vince Lombardi Trophy Recent and upcoming games 2017 season Super Bowl LII U.S. Bank Stadium (February 4, 2018) 2018 season Super Bowl
LIII Mercedes - Benz Stadium (February 3, 2019)
</item 1>

<item 2>
Sega Genesis
The Sega Genesis, known as the Mega Drive in regions outside of North America, is a 16 - bit home video game console developed and sold by Sega. The Genesis was
Sega's third console and the successor to the Master System. Sega released the console as the Mega Drive in Japan in 1988, followed by North America as the
Genesis in 1989. In 1990, the console was distributed as the Mega Drive by Virgin Mastertronic in Europe, Ozisoft in Australasia, and Tectoy in Brazil. In South
Korea, the systems were distributed by Samsung as the Super Gam * Boy and later the Super Aladdin Boy.
</item 2>

<item 3>
Madonna (entertainer)
In 2012, Madonna performed at Super Bowl XLVI halftime show, visualized by Cirque Du Soleil and Jamie King and featured special guests LMFAO, Nicki Minaj,
M.I.A. and Cee Lo Green. It became the then most-watched Super Bowl halftime show in history with 114 million viewers, higher than the game itself. It was also
revealed that the singer had signed a three-album deal with Interscope Records, who would act as the distributor in partnership with her 360 deal with Live
Nation. Her twelfth studio album, MDNA, was released in March 2012 and saw collaboration with various producers, most notably with William Orbit again and
Martin Solveig. The album was well received by music critics, with Priya Elan from NME calling it "a ridiculously enjoyable romp", citing its "psychotic,
soul-bearing stuff" as "some of the most visceral stuff she's ever done." MDNA debuted at number one on the Billboard 200 and many other countries worldwide.
Madonna surpassed Elvis Presley's record for the most number-one album by a solo artist in the UK.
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
Xbox 360
The Xbox 360's advantage over its competitors was due to the release of high profile titles from both first party and third party developers. The 2007 Game
Critics Awards honored the platform with 38 nominations and 12 wins – more than any other platform. By March 2008, the Xbox 360 had reached a software attach
rate of 7.5 games per console in the US; the rate was 7.0 in Europe, while its competitors were 3.8 (PS3) and 3.5 (Wii), according to Microsoft. At the 2008
Game Developers Conference, Microsoft announced that it expected over 1,000 games available for Xbox 360 by the end of the year. As well as enjoying exclusives
such as additions to the Halo franchise and Gears of War, the Xbox 360 has managed to gain a simultaneous release of titles that were initially planned to be
PS3 exclusives, including Devil May Cry, Ace Combat, Virtua Fighter, Grand Theft Auto IV, Final Fantasy XIII, Tekken 6, Metal Gear Solid : Rising, and L.A.
Noire.
</item 5>

<item 6>
List of Super Bowl halftime shows
The NFL does not pay the halftime show performers an appearance fee, though it covers all expenses for the performers and their entourage of band members
management, technical crew, security personnel, family, and friends. Super Bowl XXVII halftime show with Michael Jackson provided an exception, as the NFL and
Frito - Lay agreed to make a donation and provide commercial time for Jackson's Heal the World Foundation. According to Nielsen SoundScan data, the halftime
performers regularly experience significant spikes in weekly album sales and paid digital downloads due to the exposure. For Super Bowl XLIX, it was reported by
the Wall Street Journal that league officials asked representatives of potential acts if they would be willing to provide financial compensation to the NFL in
exchange for their appearance, in the form of either an up - front fee, or a cut of revenue from concert performances made after the Super Bowl. While these
reports were denied by an NFL spokeswoman, the request had, according to the Journal, received a ``chilly ''response from those involved.
</item 6>

<item 7>
Super Nintendo Entertainment System
During the NES era, Nintendo maintained exclusive control over titles released for the system—the company had to approve every game, each third-party developer
could only release up to five games per year (but some third parties got around this by using different names, for example Konami's "Ultra Games" brand), those
games could not be released on another console within two years, and Nintendo was the exclusive manufacturer and supplier of NES cartridges. However,
competition from Sega's console brought an end to this practice; in 1991, Acclaim began releasing games for both platforms, with most of Nintendo's other
licensees following suit over the next several years; Capcom (which licensed some games to Sega instead of producing them directly) and Square were the most
notable holdouts.
</item 7>

<item 8>
World Series Baseball (video game)
Sega Sports' World Series Baseball, or simply World Series Baseball, is a sports game developed by BlueSky Software and published by Sega for the Genesis/Mega
Drive and Game Gear. It is the first game in the series and was originally released in 1994. A version for the Sega 32X, "World Series Baseball starring Deion
Sanders", would follow in 1995.
</item 8>

<item 9>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 9>

<item 10>
Super Bowl XLVII halftime show
The Super Bowl XLVII halftime show occurred on February 3, 2013 at the Mercedes - Benz Superdome in New Orleans as part of Super Bowl XLVII and featured
American entertainer Beyoncé with special guests Kelly Rowland and Michelle Williams from Destiny's Child. The show was produced by Ricky Kirshner and directed
by Hamish Hamilton. It received acclaim from music critics who commented that Beyoncé once more proved her abilities during live performances. It became the
then second most watched show in Super Bowl history by garnering 110.8 million viewers. The performance, and the stadium blackout that followed, generated more
than 299,000 tweets per minute, making it the then second most tweeted moment in the history of Twitter. This would be the first Pepsi sponsored halftime show
since Prince's performance in Super Bowl XLI.
</item 10>
=== END ITEM id=7e00ad6c5b0b64e3 ===

=== ITEM id=b662fc6ff6934197 ===
Gold sentences and facts:
Sentence 0: Lee Vining (formerly, Leevining, Poverty Flat, and Lakeview) is a census-designated place in Mono County, California, United States. It is located south-southeast of Bridgeport, at an elevation of 6781 feet (2067 m). Lee Vining is located on the southwest shore of Mono Lake. The population was 222 as of the 2010 census, down from 250 reported as of 2000 by Mono County. At the previous census (1990) the town population was 398, and at the census before that (1980) it was 315.
  Fact 0.0: Lee Vining was formerly known as Leevining, Poverty Flat, and Lakeview.
  Fact 0.1: Lee Vining is a census-designated place in Mono County, California, United States.
  Fact 0.2: Lee Vining is located south-southeast of Bridgeport.
  Fact 0.3: Lee Vining is at an elevation of 6781 feet (2067 m).
  Fact 0.4: Lee Vining is located on the southwest shore of Mono Lake.
  Fact 0.5: The population of Lee Vining was 222 as of the 2010 census.
  Fact 0.6: The population of Lee Vining was 250 as of 2000, as reported by Mono County.
  Fact 0.7: The population of Lee Vining fell from 250 in 2000 to 222 in 2010.
  Fact 0.8: At the 1990 census the town population of Lee Vining was 398.
  Fact 0.9: At the 1980 census the town population of Lee Vining was 315.
Sentence 1: The Mono Lake Committee (MLC) is an environmental organization based in Lee Vining, California in the United States. Its mission is to preserve Mono Lake, by reducing diversions of water from the Eastern Sierra watersheds by the Los Angeles Department of Water and Power (LADWP).
  Fact 1.0: The Mono Lake Committee (MLC) is an environmental organization.
  Fact 1.1: The Mono Lake Committee is based in Lee Vining, California, United States.
  Fact 1.2: The mission of the Mono Lake Committee is to preserve Mono Lake.
  Fact 1.3: The mission of the Mono Lake Committee is to reduce diversions of water from the Eastern Sierra watersheds by the Los Angeles Department of Water and Power (LADWP).

Retrieved items:
<item 1>
Otzoloapan
Otzoloapan Municipality is a municipality located at the southeast of the State of Mexico. The name is from the Náhuatl 'Oceloapan' which means "river of
lynxes". It is located in the southwest part of the state bordering the state of Michoacán.
</item 1>

<item 2>
Mono Lake Committee
The Mono Lake Committee (MLC) is an environmental organization based in Lee Vining, California in the United States. Its mission is to preserve Mono Lake, by
reducing diversions of water from the Eastern Sierra watersheds by the Los Angeles Department of Water and Power (LADWP).
</item 2>

<item 3>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 3>

<item 4>
Capitan, New Mexico
Capitan is a village in Lincoln County, New Mexico, United States, located north of the Lincoln National Forest between the Capitan and Sacramento Mountains at
an elevation of 6,530 feet (1,990 m). The population was 1,443 at the 2000 census. Capitan was founded in the 1890s and incorporated in 1941.
</item 4>

<item 5>
Silver Lake (Madison, New Hampshire)
Silver Lake is a water body located in Carroll County in eastern New Hampshire, United States, in the town of Madison. The village of Silver Lake within Madison
lies at the north end of the lake. Water from Silver Lake flows via the West Branch, through the Ossipee Pine Barrens to Ossipee Lake and ultimately to the Saco
River in Maine.
</item 5>

<item 6>
Stone Lakes National Wildlife Refuge
The Stone Lakes National Wildlife Refuge, located south of Sacramento, California, lies within the Sacramento-San Joaquin delta, the destination of thousands of
migrating waterfowl, shorebirds, and other water birds. The refuge was established in 1994.
</item 6>

<item 7>
The Monterey County Herald
In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization
plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
</item 7>

<item 8>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 8>

<item 9>
Elephant Butte, New Mexico
Elephant Butte is a city in Sierra County, New Mexico, United States, near Elephant Butte Reservoir and State Park. The population was 1,390 at the 2000 census.
</item 9>

<item 10>
San Clemente, Chile
San Clemente is a city and commune administered by the municipality of San Clemente, located in the Talca Province of Chile's Maule Region.
</item 10>

<item 11>
Crowley Lake
Crowley Lake is a reservoir on the upper Owens River in southern Mono County, California, in the United States. Crowley Lake is 15 miles south of Mammoth Lakes.
</item 11>

<item 12>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 12>

<item 13>
Montana
However, at the state level, the pattern of split ticket voting and divided government holds. Democrats currently hold one of the state's U.S. Senate seats, as
well as four of the five statewide offices (Governor, Superintendent of Public Instruction, Secretary of State and State Auditor). The lone congressional
district has been Republican since 1996 and in 2014 Steve Daines won one of the state's Senate seats for the GOP. The Legislative branch had split party control
between the house and senate most years between 2004 and 2010, when the mid-term elections returned both branches to Republican control. The state Senate is, as
of 2015, controlled by the Republicans 29 to 21, and the State House of Representatives at 59 to 41.
</item 13>

<item 14>
Ramsey Crossing, California
Ramsey Crossing is an unincorporated community in Placer County, California. Ramsey Crossing is located in Long Canyon, north of Devil Peak. It lies at an
elevation of 3681 feet (1122 m).
</item 14>

<item 15>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 15>

<item 16>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 16>

<item 17>
Mariposa Grove
Mariposa Grove is a sequoia grove located near Wawona, California, United States, in the southernmost part of Yosemite National Park. It is the largest grove of
Giant Sequoias in the park, with several hundred mature examples of the tree. Two of its trees are among the 30 largest Giant Sequoias in the world. The grove
closed on July 6, 2015 for a restoration project and reopened on June 15, 2018.
</item 17>

<item 18>
Penryn, California
Penryn (Washo: pénwin ) is a census-designated place in Placer County, California, in the United States. Geographic location is . Penryn is located northeast of
Rocklin. The community's ZIP code is 95663 and the area code 916. The population was 831 at the 2010 census.
</item 18>

<item 19>
Clayton Lake State Park
Visitor activities include picnicking, camping, and fishing at the lake, as well as viewing one of the most extensive dinosaur trackways in North America.
Clayton Lake was created by the New Mexico Department of Game and Fish in 1955 as a fishing lake and winter waterfowl resting area.
</item 19>

<item 20>
Montana
Montana i/mɒnˈtænə/ is a state in the Western region of the United States. The state's name is derived from the Spanish word montaña (mountain). Montana has
several nicknames, although none official, including "Big Sky Country" and "The Treasure State", and slogans that include "Land of the Shining Mountains" and
more recently "The Last Best Place". Montana is ranked 4th in size, but 44th in population and 48th in population density of the 50 United States. The western
third of Montana contains numerous mountain ranges. Smaller island ranges are found throughout the state. In total, 77 named ranges are part of the Rocky
Mountains.
</item 20>

<item 21>
Wheatland, California
Wheatland is the second-largest city by population in Yuba County, California, United States. The population was 3,456 at the 2010 census, up from 2,275 at the
2000 census. Wheatland is located southeast of Marysville.
</item 21>

<item 22>
Mount Clarence King
Mount Clarence King, located in the Kings Canyon National Park, is named for Clarence King, who worked on the Whitney Survey, the first geological survey of
California. King later became the first chief of the United States Geological Survey.
</item 22>

<item 23>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 23>

<item 24>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 24>

<item 25>
McCormack, Minnesota
McCormack is an unorganized territory in Saint Louis County, Minnesota, United States; located near Hibbing and Balkan Township. The population was 237 at the
2000 census.
</item 25>

<item 26>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 26>

<item 27>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 27>

<item 28>
Upper Klamath Lake
Upper Klamath Lake (sometimes called Klamath Lake) (Klamath:? ews, ``lake '') is a large, shallow freshwater lake east of the Cascade Range in south - central
Oregon in the United States. The largest body of fresh water by surface area in Oregon, it is approximately 25 miles (40 km) long and 8 miles (13 km) wide and
extends northwest from the city of Klamath Falls. It sits at an average elevation of 4,140 feet (1,260 m).
</item 28>

<item 29>
International Commission on Stratigraphy
It is a subordinate body of the International Union of Geological Sciences—of which it is the largest body within the organisation—and of which it is
essentially a permanent working subcommittee that meets far more regularly than the quadrennial meetings scheduled by the IUGS, when it meets as a congress or
membership of the whole.
</item 29>

<item 30>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 30>

<item 31>
East Lake (Oregon)
East Lake is one of the twin lakes that occupy part of the Newberry Crater or caldera in Central Oregon, United States. It is located in the Deschutes National
Forest near the city of La Pine. The caldera was formed over 500,000 years ago from volcanic eruptions. East Lake's water comes from snow melt, rain fall, and
hot springs only. The average depth is , at the deepest point, and covers . East Lake is about higher in elevation and is to the east of its twin, Paulina Lake.
</item 31>

<item 32>
Whitmore Hot Springs, California
Whitmore Hot Springs (formerly, Whitmore Tubs and Whitmore Tub Spring) is an unincorporated community in Mono County, California. It is located in the Long
Valley north-northeast of Mount Morrison, at an elevation of .
</item 32>

<item 33>
List of territorial entities where English is an official language
The following is a list of territories where English is an official language, that is, a language used in citizen interactions with government officials. In
2015, there were 54 sovereign states and 27 non-sovereign entities where English was an official language. Many country subdivisions have declared English an
official language at the local or regional level.
</item 33>

<item 34>
Montana
Montana contains thousands of named rivers and creeks, 450 miles (720 km) of which are known for "blue-ribbon" trout fishing. Montana's water resources provide
for recreation, hydropower, crop and forage irrigation, mining, and water for human consumption. Montana is one of few geographic areas in the world whose
rivers form parts of three major watersheds (i.e. where two continental divides intersect). Its rivers feed the Pacific Ocean, the Gulf of Mexico, and Hudson
Bay. The watersheds divide at Triple Divide Peak in Glacier National Park.
</item 34>

<item 35>
Somes Bar, California
Somes Bar or Sommes Bar, is an unincorporated community in Siskiyou County, California, United States. Somes Bar is located on the Salmon River northwest of
Forks of Salmon. Somes Bar has a post office with ZIP code 95568, which opened in 1875. Somes Bar is named after George Somes, who found gold in the area in
1850. It was first located within Klamath County, California until it was absorbed by Siskiyou County when Klamath County was dissolved.
</item 35>

<item 36>
Mission San Carlos Borromeo de Carmelo
Mission San Carlos Borromeo de Carmelo The façade of the capilla (chapel) at Mission San Carlos Borromeo de Carmelo. Location in the Monterey Peninsula Location
3080 Rio Rd. Carmel - by - the - Sea, California, 93923 Coordinates 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861
Coordinates: 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861 Name as founded La Misión San Carlos Borromeo del Río
Carmelo English translation The Mission of Saint Charles Borromeo of the Carmel River Patron Saint Charles Borromeo Nickname (s) ``Father of the Alta California
Missions ''Founding date June 3,
</item 36>

<item 37>
Eureka Marsh
Eureka Marsh ("previously known as Palco Marsh") is an area adjacent to Humboldt Bay on the coast of the Pacific Ocean in Humboldt County, California.
</item 37>

<item 38>
Lumaco
Lumaco is a town and commune in Malleco Province in the Araucanía Region of Chile. Its name in Mapudungun means "water of "luma"". Lumaco is located to
northeast of Temuco and from Angol. It shares a boundary to the north with the communes of Purén and Los Sauces, to the east with Traiguén and Galvarino, to the
south with Cholchol and Carahue in Cautin Province, and the west with Tirúa and Contulmo in the Arauco Province of the Biobío Region.
</item 38>

<item 39>
Old Mammoth, California
Old Mammoth is a former unincorporated community now incorporated in Mammoth Lakes in Mono County, California. It lies at an elevation of 8015 feet (2443 m).
</item 39>

<item 40>
Lee Vining, California
Lee Vining (formerly, Leevining, Poverty Flat, and Lakeview) is a census-designated place in Mono County, California, United States. It is located
south-southeast of Bridgeport, at an elevation of 6781 feet (2067 m). Lee Vining is located on the southwest shore of Mono Lake. The population was 222 as of
the 2010 census, down from 250 reported as of 2000 by Mono County. At the previous census (1990) the town population was 398, and at the census before that
(1980) it was 315.
</item 40>

<item 41>
Favre Lake (Nevada)
Favre Lake is a glacial tarn in the Ruby Mountains of Elko County, Nevada, United States. It is within the Ruby Mountains Wilderness, which is administered by
the Ruby Mountains Ranger District of the Humboldt-Toiyabe National Forest. The lake is located at the head of Kleckner Canyon, at approximately , and at an
elevation of 9511 feet (2899 m). It has an area of approximately 19 acres (7.7 hectares), and a depth of up to 45 feet (13.7 m). It is one of the sources of
Kleckner Creek, which after exiting the mountains merges with other streams to form the South Fork of the Humboldt River.
</item 41>

<item 42>
Clements, California
Clements is an unincorporated community in San Joaquin County, California, United States. Clements is located on California State Route 12 and California State
Route 88 east-northeast of Lodi. Although it is unincorporated, Clements has a post office with ZIP code 95227.
</item 42>

<item 43>
Toiyabe Range
The Toiyabe Range is a mountain range in Lander and Nye counties, Nevada, United States. Most of the range is included within the Humboldt-Toiyabe National
Forest. The highest point in the range, near its southern end, is Arc Dome (11,788 feet, 3592 m), an area protected as the Arc Dome Wilderness. The highest
point in Lander County, Bunker Hill, is also located within the Toiyabe Range. The range starts in northwestern Nye County north of Tonopah, Nevada and runs
approximately 120 miles (190 km) north-northeast into southern Lander County, making it the second longest range in the state.
</item 43>

<item 44>
Weldon, California
Weldon is a census-designated place (CDP) in Kern County, California, United States. It sits at the southeast tip of Lake Isabella. Weldon is located
east-southeast of Wofford Heights, at an elevation of . The population was 2,642 at the 2010 census, up from 2,387 at the 2000 census.
</item 44>

<item 45>
Upper Town, California
Upper Town is an unincorporated community in Mono County, California. It is located about northeast of Bridgeport, at an elevation of 8061 feet (2457 m).
</item 45>

<item 46>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 46>

<item 47>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 47>

<item 48>
Lake Helena
Lake Helena is a body of water along Prickly Pear Creek in the Helena Valley of Lewis and Clark County in southwestern Montana. It is in size and is above sea
level.
</item 48>

<item 49>
Mission Nuestra Señora de la Soledad
Mission Nuestra Señora de la Soledad, known colloquially as the Soledad Mission or Mission Soledad, is a Spanish mission located near the present - day town of
Soledad, California. The mission was founded by the Franciscan order on October 9, 1791 to convert the Native Americans living in the area to Catholicism. It
was the thirteenth of California's Spanish missions, and is named for Mary, Our Lady of Solitude. The town of Soledad is named for the mission.
</item 49>

<item 50>
Huntington Lake
Huntington Lake is a reservoir in Fresno County, California on Big Creek, located in the Sierra Nevada at an elevation of 2,120 meters (6955 ft). Several
smaller streams also flow into the lake and it receives additional water from the underground tunnels of Southern California Edison's Big Creek hydroelectric
project. Water from the lake flows into Big Creek, but some is diverted by underground tunnels to the Eastwood Powerhouse, which discharges into Shaver Lake.
</item 50>
=== END ITEM id=b662fc6ff6934197 ===

=== ITEM id=2541c09d5abaadda ===
Gold sentences and facts:
Sentence 0: The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University of Arizona (as is sister station KUAS 27).
  Fact 0.0: The Tucson metro area is served by many local television stations.
  Fact 0.1: The Tucson metro area is the 68th largest designated market area (DMA) in the U.S.
  Fact 0.2: The Tucson DMA has 433,310 homes, which is 0.39% of the total U.S.
  Fact 0.3: The Tucson DMA is limited to the three counties of southeastern Arizona: Pima, Santa Cruz, and Cochise.
  Fact 0.4: KVOA 4 is an NBC station serving Tucson.
  Fact 0.5: KGUN 9 is an ABC station serving Tucson.
  Fact 0.6: KMSB-TV 11 is a Fox station serving Tucson.
  Fact 0.7: KOLD-TV 13 is a CBS station serving Tucson.
  Fact 0.8: KTTU 18 is a My Network TV station serving Tucson.
  Fact 0.9: KWBA 58 is a The CW station serving Tucson.
  Fact 0.10: KUAT-TV 6 is a PBS affiliate.
  Fact 0.11: KUAT-TV 6 is run by the University of Arizona.
  Fact 0.12: KUAS 27 is a sister station of KUAT-TV 6.
  Fact 0.13: KUAS 27 is run by the University of Arizona.
Sentence 1: Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post office closed and the town has been abandoned since.
  Fact 1.0: Allen, also known as Allen City, is a ghost town in Pima County in southern Arizona.
  Fact 1.1: Allen was founded fifty miles southeast of Ajo, c. 1880.
  Fact 1.2: The post office of Allen closed by 1886.
  Fact 1.3: Allen has been abandoned since 1886.
Sentence 2: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 2.0: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona.
  Fact 2.1: Pima County Natural Resources, Parks and Recreation manages the natural resources, parks, and recreation offerings within Pima County.
  Fact 2.2: Tucson, AZ is included within Pima County.

Retrieved items:
<item 1>
KRQQ
KRQQ is an FM radio station in Tucson, Arizona, which is licensed to broadcast on the frequency of 93.7 MHz. It has a power of 93,000 watts effective radiated
power and is owned by . Its transmitter is on Tucson Mountain. Known as 93.7 KRQ, the station plays Top 40 (CHR) music, and its primary audience or demographic
is teens and young adults. Its studios are located north of downtown Tucson along Oracle Road.
</item 1>

<item 2>
Gadsden, Arizona
Gadsden is a census-designated place (CDP) in Yuma County, Arizona, United States. The population was 953 at the 2000 census. It is part of the Yuma
Metropolitan Statistical Area.
</item 2>

<item 3>
KPBD
KPBD (89.3 FM) is a defunct American non-commercial educational radio station that was licensed to serve the community of Big Spring, the county seat of Howard
County, Texas. The station's broadcast license was held by Paulino Bernal Evangelism. The station began broadcasting in June 2005 and went dark in May 2009
which led to the cancellation of the station's broadcast license in June 2011.
</item 3>

<item 4>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 4>

<item 5>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 5>

<item 6>
Tucson, Arizona
Tucson (/ˈtuːsɒn/ /tuːˈsɒn/) is a city and the county seat of Pima County, Arizona, United States, and home to the University of Arizona. The 2010 United States
Census put the population at 520,116, while the 2013 estimated population of the entire Tucson metropolitan statistical area (MSA) was 996,544. The Tucson MSA
forms part of the larger Tucson-Nogales combined statistical area (CSA), with a total population of 980,263 as of the 2010 Census. Tucson is the second-largest
populated city in Arizona behind Phoenix, both of which anchor the Arizona Sun Corridor. The city is  located 108 miles (174 km) southeast of Phoenix and 60 mi
(97 km) north of the U.S.-Mexico border. Tucson is the 33rd largest city and the 59th largest metropolitan area in the United States. Roughly 150 Tucson
companies are involved in the design and manufacture of optics and optoelectronics systems, earning Tucson the nickname Optics Valley.
</item 6>

<item 7>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 7>

<item 8>
Pima County Natural Resources, Parks and Recreation
Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation
offerings within Pima County including Tucson, AZ.
</item 8>

<item 9>
KNCH
KNCH (90.1 FM) is the National Public Radio station for the Concho Valley of west-central Texas. Licensed to San Angelo, it is owned by Texas Tech University
and operated out of Texas Tech's campus in Lubbock. However, it is branded as a separate station.
</item 9>

<item 10>
999 ABC Broken Hill
999 ABC Broken Hill is an ABC Local Radio station based in Broken Hill and broadcasting to the surrounding outback region in New South Wales, including the
towns of Menindee, White Cliffs and Silverton.
</item 10>

<item 11>
WFBG
WFBG (1290 AM) is a news/talk radio station broadcasting in Altoona, Pennsylvania. WFBG originally broadcast on the frequency of 1310 kilohertz and was known as
"The Voice of the Alleghenies".
</item 11>

<item 12>
Summit, Arizona
Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
</item 12>

<item 13>
Phoenix (German TV station)
Phoenix (stylised as phoenıx) is a German free-to-air television channel which is operated jointly by public-service broadcasters ARD and ZDF. It broadcasts
documentaries, news, special events coverage and discussion programmes. Phoenix's headquarters are in Bonn, the former West German capital.
</item 13>

<item 14>
KPSD-FM
KPSD-FM (97.1 FM) is a radio station licensed to Eagle Butte, South Dakota. The station is owned by the South Dakota Bureau of Information and
Telecommunication, and is an affiliate of South Dakota Public Broadcasting's radio network.
</item 14>

<item 15>
Tucson, Arizona
The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of
the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are:
KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University
of Arizona (as is sister station KUAS 27).
</item 15>

<item 16>
Allen, Arizona
Allen, also known as Allen City is a ghost town in Pima County in southern Arizona. It was founded fifty miles southeast of Ajo, c. 1880. By 1886, the post
office closed and the town has been abandoned since.
</item 16>

<item 17>
KQBA
KQBA (107.5 FM, "Outlaw Country") is an American radio station licensed to Los Alamos, New Mexico, and serving the Santa Fe area and northern New Mexico. It is
owned by Hutton Broadcasting and has a country music format.
</item 17>

<item 18>
La Paz Valley, Arizona
La Paz Valley is a census-designated place in La Paz County, Arizona, United States. Its population was 699 as of the 2010 census.
</item 18>

<item 19>
KABG
KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American
General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and
the transmitter tower is located west of Los Alamos, New Mexico.
</item 19>

<item 20>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 20>
=== END ITEM id=2541c09d5abaadda ===

=== ITEM id=de7de4513c3c14cf ===
Gold sentences and facts:
Sentence 0: Attabad (), also spelt Atabad, is a town in the Gilgit-Baltistan region of northern Pakistan. It is located at 36°19'0N 74°48'0E with an altitude of 2559 metres (8398 feet), and is famous as home of the Attabad Lake.
  Fact 0.0: Attabad, also spelt Atabad, is a town in the Gilgit-Baltistan region of northern Pakistan
  Fact 0.1: Attabad is located at 36°19'0N 74°48'0E
  Fact 0.2: Attabad has an altitude of 2559 metres (8398 feet)
  Fact 0.3: Attabad is famous as the home of Attabad Lake
Sentence 1: Abul Kalam Azad expressed concern over the likelihood of violent riots, to which Mountbatten replied:At least on this question I shall give you complete assurance. I shall see to it that there is no bloodshed and riot. I am a soldier and not a civilian. Once the partition is accepted in principle, I shall issue orders to see that there are no communal disturbances anywhere in the country. If there should be the slightest agitation, I shall adopt the sternest measures to nip the trouble in the bud. Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".On 3 June 1947, the partition plan was accepted by the Congress Working Committee. Boloji states that in Punjab there were no riots but there was communal tension, while Gandhi was reportedly isolated by Nehru and Patel and observed maun vrat (day of silence). Mountbatten visited Gandhi and said he hoped that he would not oppose the partition, to which Gandhi wrote the reply: "Have I ever opposed you?"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
  Fact 1.0: Abul Kalam Azad expressed concern over the likelihood of violent riots
  Fact 1.1: Mountbatten replied that he would give complete assurance on this question
  Fact 1.2: Mountbatten said there would be no bloodshed and riot
  Fact 1.3: Mountbatten said he is a soldier and not a civilian
  Fact 1.4: Mountbatten said that once partition was accepted in principle, he would issue orders to see there were no communal disturbances anywhere in the country
  Fact 1.5: Mountbatten said that if there were the slightest agitation, he would adopt the sternest measures to nip the trouble in the bud
  Fact 1.6: Jagmohan stated that this and what followed shows the "glaring" "failure of the government machinery"
  Fact 1.7: On 3 June 1947, the partition plan was accepted by the Congress Working Committee
  Fact 1.8: Boloji states that in Punjab there were no riots but there was communal tension
  Fact 1.9: Gandhi was reportedly isolated by Nehru and Patel
  Fact 1.10: Gandhi observed maun vrat (day of silence)
  Fact 1.11: Mountbatten visited Gandhi and said he hoped Gandhi would not oppose the partition
  Fact 1.12: Gandhi wrote the reply: "Have I ever opposed you?"
  Fact 1.13: The border between India and Pakistan (the Radcliffe Line) within British India was determined by a British Government-commissioned report
  Fact 1.14: The Radcliffe Line report was prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe
  Fact 1.15: Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West Pakistan
  Fact 1.16: East Pakistan and West Pakistan were separated geographically by India
  Fact 1.17: India was formed out of the majority Hindu regions of British India
  Fact 1.18: Pakistan was formed from the majority Muslim areas of British India
Sentence 2: The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise referred to the country of India.
  Fact 2.0: The word Hindu is derived from the Indo-Aryan and Sanskrit word Sindhu, which means "a large body of water", covering "river, ocean"
  Fact 2.1: Sindhu was used as the name of the Indus river and also referred to its tributaries
  Fact 2.2: Gavin Flood states that the actual term 'hindu' first occurs as a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu)
  Fact 2.3: The term 'hindu' first occurs in the 6th-century BCE inscription of Darius I
  Fact 2.4: The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in the Zend Avesta
  Fact 2.5: The 6th-century BCE inscription of Darius I mentions the province of Hi(n)dush, referring to northwestern India
  Fact 2.6: The people of India were referred to as Hinduvān (Hindus) in the 8th century text Chachnama
  Fact 2.7: Hindavī was used as the adjective for Indian in the 8th century text Chachnama
  Fact 2.8: The term 'Hindu' in these ancient records is an ethno-geographical term and did not refer to a religion
  Fact 2.9: The Arabic equivalent Al-Hind likewise referred to the country of India

Retrieved items:
<item 1>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 1>

<item 2>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 2>

<item 3>
Hindus
The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the
name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the
people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called
Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring
to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text
Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise
referred to the country of India.
</item 3>

<item 4>
History of India
At the same time it must be noted that overwhelming majority of Muslims in India are Indian natives converted to Islam. This factor also played an important
role in the synthesis of cultures.
</item 4>

<item 5>
2011 Census of India
As per 2011 census, six major faiths - Hindus, Muslims, Christians, Sikhs, Buddhists, Jains make up over 99.4% of India's 1.21 billion population, while`` other
religions, persuasions'' (ORP) count is 8.2 million. Among the ORP faiths, six faiths - 4.957 million - strong Sarnaism, 1.026 million - strong Gond, 506,000 -
strong Sari, Donyi - Polo (302,000) in Arunachal Pradesh, Sanamahism (222,000) in Manipur, Khasi (138,000) in Meghalaya dominate. Maharashtra is having the
highest number of atheists in the country with 9,652 such people, followed by Kerala.
</item 5>

<item 6>
Culture of India
According to the 2011 census, 79.8% of the population of India practice Hinduism. Islam (14.2%), Christianity (2.3%), Sikhism (1.7%), Buddhism (0.7%) and
Jainism (0.4%) are the other major religions followed by the people of India. Many tribal religions, such as Sarnaism, are found in India, though these have
been affected by major religions such as Hinduism, Buddhism, Islam and Christianity. Jainism, Zoroastrianism, Judaism, and the Bahá'í Faith are also influential
but their numbers are smaller. Atheism and agnostics also have visible influence in India, along with a self-ascribed tolerance to other faiths. According to a
study conducted by the Pew Research Centre, India will have world's largest populations of Hindus and Muslims by 2050. India is expected to have about 311
million Muslims making up around 19–20% of the population and yet about 1.3 billion Hindus are projected to live in India comprising around 76% of the
population.
</item 6>

<item 7>
Islam in India
Islam arrived in North India in the 12th century via the Turkic invasions and has since become a part of India's religious and cultural heritage. Over the
centuries, there has been significant integration of Hindu and Muslim cultures across India and Muslims have played a notable role in economics, politics, and
culture of India.
</item 7>

<item 8>
History of India
Like other settled, agrarian societies in history, those in the Indian subcontinent have been attacked by nomadic tribes throughout its long history. In
evaluating the impact of Islam on the sub-continent, one must note that the northwestern sub-continent was a frequent target of tribes raiding from Central
Asia. In that sense, the Muslim intrusions and later Muslim invasions were not dissimilar to those of the earlier invasions during the 1st millennium. What does
however, make the Muslim intrusions and later Muslim invasions different is that unlike the preceding invaders who assimilated into the prevalent social system,
the successful Muslim conquerors retained their Islamic identity and created new legal and administrative systems that challenged and usually in many cases
superseded the existing systems of social conduct and ethics, even influencing the non-Muslim rivals and common masses to a large extent, though non-Muslim
population was left to their own laws and customs. They also introduced new cultural codes that in some ways were very different from the existing cultural
codes. This led to the rise of a new Indian culture which was mixed in nature, though different from both the ancient Indian culture and later westernized
modern Indian culture.
</item 8>

<item 9>
Attabad
Attabad (), also spelt Atabad, is a town in the Gilgit-Baltistan region of northern Pakistan. It is located at 36°19'0N 74°48'0E with an altitude of 2559 metres
(8398 feet), and is famous as home of the Attabad Lake.
</item 9>

<item 10>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
</item 10>
=== END ITEM id=de7de4513c3c14cf ===

=== ITEM id=d7deb90ae51f703e ===
Gold sentences and facts:
Sentence 0: Till dom ensamma is a song written by Mauro Scocco, and recorded by himself on the 1991 album Dr. Space dagbok, and released as a single the same year.
  Fact 0.0: Till dom ensamma is a song written by Mauro Scocco.
  Fact 0.1: Till dom ensamma was recorded by Mauro Scocco himself on the 1991 album Dr. Space dagbok.
  Fact 0.2: Till dom ensamma was released as a single in 1991.
Sentence 1: Mauro Scocco (born 11 September 1962) is a Swedish pop artist of Italian descent. He has been described as "one of the sharpest songwriters in Sweden". Scocco was the singer for the pop group Ratata (1980–83) transformed into a duo with Johan Ekelund (1983–89). After Ratata, Scocco has continued as a solo artist since. In 2014, he cooperated with Plura Jonsson releasing a joint album as "Mauro & Plura".
  Fact 1.0: Mauro Scocco was born on 11 September 1962.
  Fact 1.1: Mauro Scocco is a Swedish pop artist of Italian descent.
  Fact 1.2: Mauro Scocco has been described as 'one of the sharpest songwriters in Sweden'.
  Fact 1.3: Mauro Scocco was the singer for the pop group Ratata (1980–83).
  Fact 1.4: Ratata was transformed into a duo with Johan Ekelund (1983–89).
  Fact 1.5: Mauro Scocco has continued as a solo artist since Ratata.
  Fact 1.6: In 2014, Mauro Scocco cooperated with Plura Jonsson, releasing a joint album as 'Mauro & Plura'.

Retrieved items:
<item 1>
Ann Jäderlund
Ann Jäderlund (born 1955) is a Swedish poet and playwright. She made her literary debut in 1985 with the poetry collection "Vimpelstaden". Other collections are
"Snart går jag i sommaren ut" from 1990 and "I en cylinder i vattnet av vattengråt" from 2006. She was awarded the Dobloug Prize in 2004.
</item 1>

<item 2>
Adolf Fredrik Lindblad
Adolf Fredrik Lindblad (1 February 1801, Skänninge – 23 August 1878, Linköping) was a Swedish composer from the Romantic era. He is mostly known for his
compositions of Swedish song or "lieder", of which he produced over 200. His other well-known compositions include his "Symphony No. 1 in C major", "Symphony
No. 2 in D major", and an opera titled "Frondörerna" ("The Rebels"). He was a well-respected friend of Felix Mendelssohn, and had a collaborative relationship
with the famous Swedish soprano, Jenny Lind.
</item 2>

<item 3>
Långa nätter
Långa nätter is the debut album by singer-songwriter Melissa Horn, released April 30, 2008, on Sony Music Entertainment. It was produced by Lasse Englund and
Jan Radesjö. The album features the singles "Långa nätter", "En famn för mig" and "Som jag hade dig förut", a duet with Lars Winnerbäck.
</item 3>

<item 4>
Tittsworth
Jesse Tittsworth (born 26 February 1979), better known under his stage name Tittsworth, is an American DJ, producer, night club owner, and record label owner.
He has worked with the likes of Q-Tip, Theophilus London, Pitbull, Kid Sister and more. He has been featured on MTV, VIBE, Pitchfork, XLR8R, and countless other
outlets.
</item 4>

<item 5>
Stig Olin
He was the father of actress Lena Olin and singer Mats Olin. He was married to film actresses Britta Holmberg and Helena Kallenbäck.
</item 5>

<item 6>
Till dom ensamma
Till dom ensamma is a song written by Mauro Scocco, and recorded by himself on the 1991 album Dr. Space dagbok, and released as a single the same year.
</item 6>

<item 7>
Ellen Dickson
Ellen Dickson (18194 July 1878) was an English composer who also used the pseudonym Dolores Dickson. She was born in Woolwich, England and died in Lyndhurst,
England.
</item 7>

<item 8>
Clara Morris
Clara Morris (March 17, 1849 – November 20, 1925) (her birth date is sometimes given as 1846/48) was an American actress.
</item 8>

<item 9>
Bodil Udsen
She was a student at the Rysensteen Gymnasium in Copenhagen in 1944 and entered film in 1955. She also worked extensively in Danish theatre and appeared in the
Danish TV series Huset på Christianshavn as Emma from 1970 to 1977.
</item 9>

<item 10>
Livia Millhagen
Millhagen was born in Stockholm and studied at Malmö Theatre Academy 1995–99. In 1997 she appeared at the Royal Dramatic Theatre in August Strindberg's
"Fadren", directed by Staffan Valdemar Holm, and she is a regular cast member at that theatre.
</item 10>
=== END ITEM id=d7deb90ae51f703e ===
