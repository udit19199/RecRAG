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

=== ITEM id=1acf10f5b8d38c34 ===
Gold sentences and facts:
Sentence 0: Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England Book Awards in 1997.
  Fact 0.0: Berg was born in Saint Paul, Minnesota, USA.
  Fact 0.1: Berg lived in Boston before living in Chicago.
  Fact 0.2: Berg studied English at the University of Minnesota.
  Fact 0.3: Berg later ended up with a nursing degree.
  Fact 0.4: Berg's writing career started when she won an essay contest in Parents magazine.
  Fact 0.5: Berg's novels have sold in large numbers since her debut novel in 1993.
  Fact 0.6: Berg's novels have received several awards and nominations since her debut novel in 1993.
  Fact 0.7: Some critics have tagged Berg's novels as sentimental.
  Fact 0.8: Berg won the New England Book Awards in 1997.
Sentence 1: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 1.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 1.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 1.2: The Mississippi River flows entirely in the United States.
  Fact 1.3: The Mississippi River's drainage basin reaches into Canada.
  Fact 1.4: The Mississippi River rises in northern Minnesota.
  Fact 1.5: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km).
  Fact 1.6: The Mississippi River flows to the Mississippi River Delta at the Gulf of Mexico.
  Fact 1.7: The Mississippi River has many tributaries.
  Fact 1.8: The Mississippi's watershed drains all or parts of 31 U.S. states.
  Fact 1.9: The Mississippi's watershed drains all or parts of 2 Canadian provinces.
  Fact 1.10: The Mississippi's watershed lies between the Rocky and Appalachian Mountains.
  Fact 1.11: The Mississippi ranks as the fourth-longest river in the world.
  Fact 1.12: The Mississippi ranks as the fifteenth-largest river in the world by discharge.
  Fact 1.13: The Mississippi River borders or passes through Minnesota.
  Fact 1.14: The Mississippi River borders or passes through Wisconsin.
  Fact 1.15: The Mississippi River borders or passes through Iowa.
  Fact 1.16: The Mississippi River borders or passes through Illinois.
  Fact 1.17: The Mississippi River borders or passes through Missouri.
  Fact 1.18: The Mississippi River borders or passes through Kentucky.
  Fact 1.19: The Mississippi River borders or passes through Tennessee.
  Fact 1.20: The Mississippi River borders or passes through Arkansas.
  Fact 1.21: The Mississippi River borders or passes through Mississippi.
  Fact 1.22: The Mississippi River borders or passes through Louisiana.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the Mississippi River's confluence with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul.
  Fact 2.3: Saint Paul is the state's capital.
  Fact 2.4: Minneapolis is abundantly rich in water.
  Fact 2.5: Minneapolis has 13 lakes.
  Fact 2.6: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.7: Many of Minneapolis's water features are connected by parkways in the Chain of Lakes.
  Fact 2.8: Many of Minneapolis's water features are connected by the Grand Rounds National Scenic Byway.
  Fact 2.9: Minneapolis was once the world's flour milling capital.
  Fact 2.10: Minneapolis was once a hub for timber.
  Fact 2.11: Minneapolis and its surrounding region are the primary business center between Chicago and Seattle.
  Fact 2.12: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.13: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.14: Minneapolis is an integral link to the global economy.
  Fact 2.15: Minneapolis is categorized as a global city.
Sentence 3: Newgate School is a post-secondary non-profit vocational-technical school for residents of Minneapolis and Saint Paul, Minnesota and the surrounding area. Newgate provides tuition-free automotive vocational training and technical career placement opportunities for low income adults. It offers professional automotive technical certification in three areas: Auto-body Repair, Auto mechanics and Detailing. Graduates are qualified to work as career apprentices in the auto services industry. Newgate’s practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional educational settings or for whom English is a second language. In 1981, Newgate pioneered the concept of using the sales of car donations as the single funding source for the school, thereby eliminating the dependence on tax-based government funding for support. Newgate began its Wheels for Women Program in 1996. Donated cars are repaired by the students and provided at no cost to single moms referred by social service agencies like the Jeremiah Program or Lutheran Social Services. Newgate provides approximately 50 cars per year through the Wheels program. In 2004, with bonds financed by the City of Minneapolis, the school constructed a new modern training facility and expanded its Auto Mechanics Training program.
  Fact 3.0: Newgate School is a post-secondary non-profit vocational-technical school.
  Fact 3.1: Newgate School serves residents of Minneapolis and Saint Paul, Minnesota and the surrounding area.
  Fact 3.2: Newgate provides tuition-free automotive vocational training for low income adults.
  Fact 3.3: Newgate provides technical career placement opportunities for low income adults.
  Fact 3.4: Newgate offers professional automotive technical certification in Auto-body Repair.
  Fact 3.5: Newgate offers professional automotive technical certification in Auto mechanics.
  Fact 3.6: Newgate offers professional automotive technical certification in Detailing.
  Fact 3.7: Graduates of Newgate are qualified to work as career apprentices in the auto services industry.
  Fact 3.8: Newgate's practical, hands-on approach to teaching technical skills is highly successful with students who struggle in traditional educational settings.
  Fact 3.9: Newgate's practical, hands-on approach to teaching technical skills is highly successful with students for whom English is a second language.
  Fact 3.10: In 1981, Newgate pioneered using the sales of car donations as the single funding source for the school.
  Fact 3.11: Newgate's use of car donation sales as its single funding source eliminated dependence on tax-based government funding for support.
  Fact 3.12: Newgate began its Wheels for Women Program in 1996.
  Fact 3.13: Donated cars are repaired by Newgate students.
  Fact 3.14: Donated cars are provided at no cost to single moms.
  Fact 3.15: The single moms are referred by social service agencies like the Jeremiah Program.
  Fact 3.16: The single moms are referred by social service agencies like Lutheran Social Services.
  Fact 3.17: Newgate provides approximately 50 cars per year through the Wheels program.
  Fact 3.18: In 2004, Newgate constructed a new modern training facility with bonds financed by the City of Minneapolis.
  Fact 3.19: In 2004, Newgate expanded its Auto Mechanics Training program.

Retrieved items:
<item 1>
Geography of the United States
The United States shares land borders with Canada (to the north) and Mexico (to the south), and a territorial water border with Russia in the northwest, and two
territorial water borders in the southeast between Florida and Cuba, and Florida and the Bahamas. The contiguous forty-eight states are otherwise bounded by the
Pacific Ocean on the west, the Atlantic Ocean on the east, and the Gulf of Mexico to the southeast. Alaska borders the Pacific Ocean to the south, the Bering
Strait to the west, and the Arctic Ocean to the north, while Hawaii lies far to the southwest of the mainland in the Pacific Ocean.
</item 1>

<item 2>
Petroleum Street Bridge
The Petroleum Street Bridge is a girder bridge connecting the North Side and South Side neighborhoods of Oil City, Pennsylvania and crosses the Allegheny River.
The bridge sits just downstream from the confluence of Oil Creek and the Allegheny River. The 1995 structure carries two lanes of U.S. Route 62 and was built
during a decade of major refurbishments of Upper Allegheny crossings. Previously, a 1910 truss bridge stood on the site; this structure replaced an earlier
wooden bridge.
</item 2>

<item 3>
Margate City Schools
The Margate City Schools are a community public school district that serves students in kindergarten through eighth grade from Margate City, in Atlantic County,
New Jersey, United States. Students from Longport Borough, a non-operating school district, jointly attend the district's schools.
</item 3>

<item 4>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 4>

<item 5>
Delaware Memorial Bridge
The Delaware Memorial Bridge is a twin suspension bridge crossing the Delaware River. The toll bridges carry Interstate 295 and U.S. Route 40 between Delaware
and New Jersey. The bridge was designed by the firm known today as HNTB with consulting help from engineer Othmar Ammann, whose other designs include the Walt
Whitman Bridge (which is similar in appearance, except for the fact that it is a single span) and Verrazzano-Narrows Bridge. It is also one of only two
crossings of the Delaware River with both U.S. Highway and Interstate Highway designations, the other being the Benjamin Franklin Bridge.
</item 5>

<item 6>
Vero Beach, Florida
City of Vero Beach, Florida City Nickname (s): Hibiscus City Motto (s): Where the Tropics Begin Location in Indian River County and the state of Florida Vero
Beach Location in the United States Vero Beach Vero Beach (the US) Show map of Florida Show map of the US Show all Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿
27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿ 27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Country United States State
Florida County Indian River Settled 1870 Incorporated (Vero) 1919 Incorporated (Vero Beach) 1925 Government Type Commission - Manager Area City 13.34 sq mi
(34.56 km) Land 11.44 sq mi (29.63 km) Water 1.91 sq mi (4.93 km) 14.
</item 6>

<item 7>
Dead Horse Bay
Dead Horse Bay is a small water body off Barren Island, between the Gerritsen Inlet and Rockaway Inlet in the New York City borough of Brooklyn.
</item 7>

<item 8>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 8>

<item 9>
Mamaroneck River
The Mamaroneck River is a freshwater stream located in Southern Westchester County, New York. The river forms in White Plains and Harrison and flows south
through Mamaroneck Town and Village, where it empties into Mamaroneck Harbor and Long Island Sound. The name of the river comes from a local native American
word meaning, "where the fresh water meets the salt water." The river flows into Long Island Sound.
</item 9>

<item 10>
Allegheny River
The Allegheny River (/ ˌæləˈɡeɪni / AL - ə - GAY - nee) is a principal tributary of the Ohio River; it is located in the Eastern United States. The Allegheny
River joins with the Monongahela River to form the Ohio River at the ``Point ''of Point State Park in Downtown Pittsburgh, Pennsylvania. The Allegheny River is,
by volume, the main headstream of the Ohio River.
</item 10>

<item 11>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 11>

<item 12>
Winding Gulf, West Virginia
Winding Gulf is an unincorporated community in Raleigh County, West Virginia, United States. Winding Gulf is located on Winding Gulf south of Sophia.
</item 12>

<item 13>
Missouri
Missouri is landlocked and borders eight different states as does its neighbor, Tennessee. No state in the U.S. touches more than eight. Missouri is bounded by
Iowa on the north; by Illinois, Kentucky, and Tennessee across the Mississippi River on the east; on the south by Arkansas; and by Oklahoma, Kansas, and
Nebraska (the last across the Missouri River) on the west. Whereas the northern and southern boundaries are straight lines, the Missouri Bootheel protrudes
southerly into Arkansas. The two largest rivers are the Mississippi (which defines the eastern boundary of the state) and the Missouri River (which flows from
west to east through the state) essentially connecting the two largest metros of Kansas City and St. Louis.
</item 13>

<item 14>
Wallagaraugh River
The Wallagaraugh River is a perennial river of the Genoa River catchment, with its headwaters located in the South Coast region of New South Wales and its lower
reaches located in the East Gippsland region of Victoria, Australia.
</item 14>

<item 15>
Murrah River
Formed by the confluence of the Mumbulla Creek and Dry River, approximately southeast by south of Quaama, the Murrah River flows generally east, before flowing
into Murrah Lagoon and reaching its mouth into the Tasman Sea of the South Pacific Ocean north of Murrah Beach. The length of the course of the river varies
between and .
</item 15>

<item 16>
Victoria, Texas
Victoria is located 30 miles inland from the Gulf of Mexico. It is a regional hub for a seven - county area known as the ``Golden Crescent '', and serves a
retail trade area of over 250,000 people. Victoria is known as`` The Crossroads'' because of its location within a two - hour drive of Corpus Christi, Houston,
San Antonio, and Austin.
</item 16>

<item 17>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 17>

<item 18>
Mexico Beach, Florida
Mexico Beach is a city in Bay County, Florida, United States. It is located southeast of Panama City. The population was 1,072 at the 2010 census. The community
was extensively damaged by Hurricane Michael on October 10, 2018. The Federal Emergency Management Agency (FEMA) declared the community "wiped out" in the
aftermath of the hurricane's devastating impact.
</item 18>

<item 19>
Clearwater River (Quebec)
The Clearwater River (in French: Rivière à l'Eau Claire) is a river flowing on the east shore of Lake Guillaume-Delisle (formerly designated "Richmond Gulf"),
which empties into the Hudson Bay. The "Clearwater River" is located in Nunavik, in the west of the Labrador peninsula, in the administrative region of
Nord-du-Québec, in Quebec, in Canada. This river drains Clearwater Lake into Lac Guillaume-Delisle.
</item 19>

<item 20>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf's basin is roughly oval and is approximately 810 nautical
miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida Straits
between the U.S. and Cuba, and with the Caribbean (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and Cuba. With the
narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km (615,000 sq mi).
Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion Imperial gallons,
660 quadrillion US gallons, 2.5 million km or 600,000 cu mi).
</item 20>

<item 21>
Winyah Bay
Winyah Bay is a coastal estuary that is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River in Georgetown County, in
eastern South Carolina. Its name comes from the Winyaw, who used to inhabit the region during the eighteenth century. The historic port city of Georgetown is
located on the bay, and the bay generally serves as the terminating point for the Grand Strand.
</item 21>

<item 22>
Cedar Bayou
Cedar Bayou is a salt water channel on the Texas coast that separates San Jose Island from Matagorda Island. The pass serves as a water exchange between the
Gulf of Mexico and the San Antonio, Matagorda and Aransas Bay systems.
</item 22>

<item 23>
Gulf of Mexico
The Gulf of Mexico (Spanish: Golfo de México) is an ocean basin and a marginal sea of the Atlantic Ocean,  largely surrounded by the North American continent.
It is bounded on the northeast, north and northwest by the Gulf Coast of the United States, on the southwest and south by Mexico, and on the southeast by Cuba.
The U.S. states of Texas, Louisiana, Mississippi, Alabama, and Florida border the Gulf on the north, which are often referred to as the "Third Coast", in
comparison with the U.S. Atlantic and Pacific coasts.
</item 23>

<item 24>
Milan, New Orleans
Milan is a neighborhood of the city of New Orleans, Louisiana, U.S.A. A sub-district of the Central City/Garden District Area, its boundaries as defined by the
City Planning Commission are: South Claiborne Avenue to the north, Toledano Street and Louisiana Avenue to the east, St. Charles Avenue to the south, and
Napoleon Avenue to the west.
</item 24>

<item 25>
Dolores River
The Dolores River is a tributary of the Colorado River, approximately long, in the U.S. states of Colorado and Utah. The river drains a rugged and arid region
of the Colorado Plateau west of the San Juan Mountains. Its name derives from the Spanish "El Rio de Nuestra Señora de Dolores", River of Our Lady of Sorrows.
The river was explored and possibly named by Juan Maria Antonio Rivera during a 1765 expedition from Santa Fe.
</item 25>

<item 26>
Bergen, North Holland
Bergen () is a municipality and a town in the Netherlands, in the province of North Holland. Its North Sea beaches make it a popular destination for tourists.
In 2001, the municipality was formed from a merger of the former municipalities of Egmond, Schoorl, and the smaller community of Bergen proper that had existed
since 1811.
</item 26>

<item 27>
Mexico City
The city grew as the population did, coming up against the lake's waters. As the depth of the lake water fluctuated, Mexico City was subject to periodic
flooding. A major labor draft, the desagüe, compelled thousands of Indians over the colonial period to work on infrastructure to prevent flooding. Floods were
not only an inconvenience but also a health hazard, since during flood periods human waste polluted the city's streets. By draining the area, the mosquito
population dropped as did the frequency of the diseases they spread. However, draining the wetlands also changed the habitat for fish and birds and the areas
accessible for Indian cultivation close to the capital.
</item 27>

<item 28>
Fortore
The river rises from the slopes of Monte Altieri, which reaches above sea level. The Fortore, on the Adriatic side of the Apennines, collects the waters of four
small streams about from San Bartolomeo in Galdo. From there it runs in a northerly direction through a narrow and twisting valley between Daunian Mountains.
After , near Castelvetere in Val Fortore, it exits from the province of Benevento. In its lower course it forms the border between the provinces of Campobasso
and Foggia. The Fortore flows into the Adriatic Sea not far from Lake Lesina.
</item 28>

<item 29>
Taggerty River
The Taggerty River, a minor inland perennial river of the Goulburn Broken catchment, part of the Murray-Darling basin, is located in the lower South Eastern
Highlands bioregion and Northern Country/North Central regions of the Australian state of Victoria. The headwaters of the Taggerty River rise on the
northwestern slopes of the Yarra Ranges, below Lake Mountain and descend to flow into the Steavenson River near .
</item 29>

<item 30>
East Jersey
The Province of East Jersey, along with the Province of West Jersey, between 1674 and 1702 in accordance with the Quintipartite Deed were two distinct political
divisions of the Province of New Jersey, which became the U.S. state of New Jersey. The two provinces were amalgamated in 1702. East Jersey's capital was
located at Perth Amboy. Determination of an exact location for a border between West Jersey and East Jersey was often a matter of dispute.
</item 30>

<item 31>
Indian River (New Hampshire)
The Indian River is a long river located in western New Hampshire in the United States. The river is a tributary of the Mascoma River, which in turn flows to
the Connecticut River and ultimately Long Island Sound.
</item 31>

<item 32>
Staaten River
The river rises of the western slopes of the Great Dividing Range approximately west of Cairns. The river flows generally northwest to the Staaten River
National Park and then west, joined by eleven minor tributaries before reaching its mouth and emptying into the Gulf of Carpentaria. From source to mouth the
river's waters overflow into intertwining lagoons that create an enormous wetland sanctuary for a vast array of unique wildlife and plants. When the rains of
the wet season cease, the Staaten River retreats from the floodplains and wetlands and becomes little more than a thread trickling down wide sand banks and a
string of important lagoon refuges. The river descends over its course.
</item 32>

<item 33>
Maria River (Australia)
Maria River, a watercourse of the Hastings River catchment, is located in the Mid North Coast region of New South Wales, Australia.
</item 33>

<item 34>
Barguelonne
The Barguelonne () is a long river in the Lot, Tarn-et-Garonne and Lot-et-Garonne "départements", southwestern France. Its source is near Terry, a hamlet in
Pern. It flows generally southwest. It is a right tributary of the Garonne into which it flows between Golfech and Lamagistère.
</item 34>

<item 35>
Mississippi River
The Mississippi River has the world's fourth - largest drainage basin (``watershed ''or`` catchment''). The basin covers more than 1,245,000 square miles
(3,220,000 km), including all or parts of 31 U.S. states and two Canadian provinces. The drainage basin empties into the Gulf of Mexico, part of the Atlantic
Ocean. The total catchment of the Mississippi River covers nearly 40% of the landmass of the continental United States. The highest point within the watershed
is also the highest point of the Rocky Mountains, Mount Elbert at 14,440 feet (4,400 m).
</item 35>

<item 36>
Shark River Inlet
The Shark River Inlet is an inlet that connects the Atlantic Ocean with the Shark River, located entirely in Monmouth County, New Jersey, United States. The
Shark River Inlet acts as a border between the towns of Belmar and Avon-by-the-Sea at the Atlantic Ocean. The Shark River Inlet is the only river inlet
exclusively in Monmouth County that drains directly into the Atlantic Ocean; the Shrewsbury and Navesink rivers drain into Sandy Hook Bay (part of the much
larger Lower New York Bay), and the Manasquan River is shared with Ocean County.
</item 36>

<item 37>
Montclair-Boonton Line
Trains along the Montclair-Boonton Line heading eastward usually originate at Hackettstown, Mount Olive, Lake Hopatcong, Dover, or Montclair State University,
bound for either Hoboken Terminal or New York Penn Station.
</item 37>

<item 38>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 38>

<item 39>
Irish Channel, New Orleans
Irish Channel (French: "Manche irlandaise", Irish: "Cainéal na hÉireann") is a neighborhood of the city of New Orleans. A subdistrict of the Central City/Garden
District Area, its boundaries as defined by the New Orleans City Planning Commission are: Magazine Street to the north, First Street to the east, the
Mississippi River to the south and Toledano Street to the west.
</item 39>

<item 40>
Ford Motor Company Edgewater Assembly Plant
The Ford Motor Company Edgewater Assembly Plant was located in Edgewater, Bergen County, New Jersey, United States. The factory began operations in 1930 and was
closed in 1955, having been replaced by the Mahwah Assembly plant. The building was built in 1929 and added to the National Register of Historic Places on
September 15, 1983, located at 309 River Road. The building was torn down in 2006 and replaced with a residential development.
</item 40>

<item 41>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 41>

<item 42>
Bayville, New Jersey
Bayville is an unincorporated community located within Berkeley Township in Ocean County, New Jersey, United States. The area is served as United States Postal
Service ZIP Code 08721. As of the 2010 United States Census, the population for ZIP Code Tabulation Area (ZCTA) 08721 was 20,512. Central Regional High School
is the local high school for the area.
</item 42>

<item 43>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 43>

<item 44>
Trammels, Missouri City, Texas
Trammels was an unincorporated area near State Highway 6 in eastern Fort Bend County. The one-time community was annexed by the municipality of Missouri City, a
Houston suburb. Trammels was located fourteen miles northeast of Richmond at the junction of a graded and drained road and Texas State Highway 6.
</item 44>

<item 45>
Ohio River
The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its
length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the
Mississippi River at the city of Cairo, Illinois.
</item 45>

<item 46>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf of Mexico basin is roughly oval and is approximately 810
nautical miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida
Straits between the U.S. and Cuba, and with the Caribbean Sea (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and
Cuba. With the narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km
(615,000 sq mi). Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion
Imperial gallons, 660 quadrillion US gallons, 2.5 million km or 600,000 cu mi). The Gulf of Mexico is one of the most important offshore petroleum production
regions in the world, comprising one - sixth of the United States' total production.
</item 46>

<item 47>
Tijuana River
The Arroyo de las Palmas, the main tributary of the Tijuana River, flows out of the mountains to the east into the reservoir behind the Abelardo L. Rodríguez
Dam. Downstream from the Rodríguez Dam, water flows through Tijuana in a concrete channel to the international border; there it continues west through the
Tijuana River Valley for a distance of about nine miles to the estuary and then to the Pacific Ocean.
</item 47>

<item 48>
Store Lungegårdsvannet
Store Lungegårdsvannet is a bay located in the city and municipality of Bergen in Hordaland county, Norway. The bay separates the city centre, located in the
borough of Bergenhus, from the southern boroughs of the city, Årstad, Fana, and Ytrebygda. The bay is situated at the end of the Puddefjorden.
</item 48>

<item 49>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 49>

<item 50>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 50>
=== END ITEM id=1acf10f5b8d38c34 ===

=== ITEM id=8234417ae06336fd ===
Gold sentences and facts:
Sentence 0: Ty Cobb holds the record for highest career batting average with. 366, 9 points higher than Rogers Hornsby who has the second highest average in history at. 358. The record for lowest career batting average for a player with more than 2,500 at - bats belongs to Bill Bergen, a catcher who played from 1901 to 1911 and recorded a. 170 average in 3,028 career at - bats. The modern - era record for highest batting average for a season is held by Napoleon Lajoie, who hit. 426 in 1901, the first year of play for the American League. The modern - era record for lowest batting average for a player that qualified for the batting title is held by Rob Deer, who hit. 179 in 1991. While finishing six plate appearances short of qualifying for the batting title, Adam Dunn of the Chicago White Sox hit. 159 for the 2011 season, twenty points (and 11.2%) lower than the record. The highest batting average for a rookie was. 408 in 1911 by Shoeless Joe Jackson.
  Fact 0.0: Ty Cobb holds the record for highest career batting average, at .366.
  Fact 0.1: Ty Cobb's .366 career average is 9 points higher than Rogers Hornsby's .358, the second highest average in history.
  Fact 0.2: The record for lowest career batting average for a player with more than 2,500 at-bats belongs to Bill Bergen.
  Fact 0.3: Bill Bergen was a catcher who played from 1901 to 1911.
  Fact 0.4: Bill Bergen recorded a .170 average in 3,028 career at-bats.
  Fact 0.5: The modern-era record for highest batting average for a season is held by Napoleon Lajoie.
  Fact 0.6: Napoleon Lajoie hit .426 in 1901, the first year of play for the American League.
  Fact 0.7: The modern-era record for lowest batting average for a player who qualified for the batting title is held by Rob Deer.
  Fact 0.8: Rob Deer hit .179 in 1991.
  Fact 0.9: Adam Dunn of the Chicago White Sox finished six plate appearances short of qualifying for the batting title.
  Fact 0.10: Adam Dunn hit .159 for the 2011 season.
  Fact 0.11: Adam Dunn's .159 was twenty points (and 11.2%) lower than the record.
  Fact 0.12: The highest batting average for a rookie was .408, set in 1911 by Shoeless Joe Jackson.
Sentence 1: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.
  Fact 1.0: The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio.
  Fact 1.1: The Cleveland Indians compete in Major League Baseball (MLB) as a member club of the American League (AL) Central division.
  Fact 1.2: The Cleveland Indians have played at Progressive Field since a date not stated in the sentence.
  Fact 1.3: The team's spring training facility is Goodyear Ballpark in Goodyear, Arizona.
  Fact 1.4: Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships.
  Fact 1.5: The Indians won World Series championships in 1920 and 1948.
  Fact 1.6: Since 1901, the Indians have won 10 Central Division titles.
  Fact 1.7: Since 1901, the Indians have won six American League pennants.
  Fact 1.8: The Indians' current World Series championship drought is the longest active drought among all 30 current Major League teams.
Sentence 2: He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners on March 1, 1988, playing five games for them in the 1989 season.
  Fact 2.0: The Indians released Wilson following the 1986 season.
  Fact 2.1: After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle Mariners on March 1, 1988.
  Fact 2.2: Wilson played five games for the Seattle Mariners in the 1989 season.

Retrieved items:
<item 1>
Lehigh Valley IronPigs
The Lehigh Valley IronPigs are a professional Minor League Baseball team that plays in the International League. The IronPigs are the Triple-A affiliate of the
Philadelphia Phillies. The team plays their home games at Coca-Cola Park in Allentown, Pennsylvania. Coca-Cola Park, which opened for the start of the IronPigs'
first season in 2008, seats up to 8,100, with a capacity of 10,000, and cost $50.25 million to complete. In 2016, "Forbes" listed the IronPigs as the
fourth-most valuable Minor League Baseball team with a value of $43 million.
</item 1>

<item 2>
Major League Baseball wild card
In Major League Baseball (MLB), the wild - card teams are the two teams in each of the two leagues (American and National) that have qualified for the
postseason despite failing to win their division. Both teams in each league possess the two best winning percentages in their respective league after the three
division winners. The wild card was first instituted in MLB in 1994, with one wild - card team per league advancing to the Division Series in the postseason to
face a division winner. In 2012, the system was modified to add a second wild - card team per league and pit each league's wild - card teams against each other
in a play - in game -- the MLB wild - card game -- the winner of which would then advance to the Division Series and play the team with the best record. This
system ensures that the team with the second - best record in each league, after the three division winners and the team with the first - best record in the
league that is a non-division winner, will also get a postseason berth, even if it is n't a division champion.
</item 2>

<item 3>
1999 Major League Baseball draft
Massachusetts) 18 Richard Stahl Baltimore Orioles Newton County HS (Covington, Georgia) 19 Alex Ríos Toronto Blue Jays OF San Pedro Martin HS (Guaynabo, PR) 20
Vince Faison San Diego Padres OF Toombs County HS (Lyons, Georgia) 21 Larry Bigbie Baltimore Orioles OF Ball State University 22 Matt Ginter Chicago White Sox
Mississippi State University 23 Keith Reed Baltimore Orioles OF Providence College 24 Kurt Ainsworth San Francisco Giants Louisiana State University 25 Mike
MacDougal Kansas City Royals Wake Forest University 26 Ben Christensen Chicago Cubs Wichita State University 27 David Walling New York Yankees University of
Arkansas 28 Gerik Baxter San Diego Padres Edmonds Woodway HS (Edmonds, Washington) 29 Omar Ortíz San Diego Padres University of Texas - Pan American 30 Chance
Caple St. Louis Cardinals Texas A&M University
</item 3>

<item 4>
Miguel Cabrera
José Miguel Cabrera Torres (born April 18, 1983), commonly known as Miguel Cabrera and nicknamed "Miggy", is a Venezuelan professional baseball player. He is
the first baseman for the Detroit Tigers of Major League Baseball (MLB). Since his debut in 2003 he has been a two-time American League (AL) Most Valuable
Player (MVP) award winner, a four-time AL batting champion, and an 11-time MLB All-Star. He has played at first and third base for most of his major league
career, but primarily played left and right field before 2006. He claimed the 17th MLB Triple Crown in 2012, the first to do so in 45 seasons.
</item 4>

<item 5>
Batting average
Ty Cobb holds the record for highest career batting average with. 366, 9 points higher than Rogers Hornsby who has the second highest average in history at.
358. The record for lowest career batting average for a player with more than 2,500 at - bats belongs to Bill Bergen, a catcher who played from 1901 to 1911 and
recorded a. 170 average in 3,028 career at - bats. The modern - era record for highest batting average for a season is held by Napoleon Lajoie, who hit. 426 in
1901, the first year of play for the American League. The modern - era record for lowest batting average for a player that qualified for the batting title is
held by Rob Deer, who hit. 179 in 1991. While finishing six plate appearances short of qualifying for the batting title, Adam Dunn of the Chicago White Sox hit.
159 for the 2011 season, twenty points (and 11.2%) lower than the record. The highest batting average for a rookie was. 408 in 1911 by Shoeless Joe Jackson.
</item 5>

<item 6>
Ichiro Suzuki
Between his major league career in both Japan and the United States, Ichiro has the most hits by any player in top - tier professional leagues. He also has
recorded the most hits of all Japanese born players in MLB history.
</item 6>

<item 7>
Jim Delsing
His first professional contract was at the age of 16 in 1942 with Green Bay in the Wisconsin State League; he would spend five seasons in the minor leagues.
During his career, which spanned 822 games over 10 seasons, he played for the Chicago White Sox, New York Yankees, St. Louis Browns (whom he was playing for
when he pinch ran for Gaedel), Detroit Tigers, and Kansas City Athletics. His best year with the bat was in 1953, when he hit .288 with 11 home runs.
</item 7>

<item 8>
Lee Smith (baseball)
A native of Jamestown in Bienville Parish in north Louisiana, Smith was scouted by Buck O'Neil and drafted by the Cubs in the 1975 MLB Draft. Smith was an
intimidating figure on the pitcher's mound at 6 feet, 6 inches (1.98 m) and 265 pounds (120 kg) with a 95-mile per hour (150 km/h) fastball. In , Smith set a
National League (NL) record with 47 saves for the St. Louis Cardinals, and was runner-up for the league's Cy Young Award; it was the second of three times he
led the NL in saves, and he later led the American League (AL) once while with the Baltimore Orioles in . He also set the major league career record for games
finished (802), and his 1,022 career games pitched were the third-most in history when he retired; he still holds the team records for career saves for the Cubs
(180), and he also held the Cardinals record (160) until 2006.
</item 8>

<item 9>
List of Major League Baseball single-game hits leaders
43 different players have recorded at least six hits in an extra-inning Major League Baseball (MLB) game to date. Only Jimmie Foxx has accomplished the feat
more than once in his career and no player has ever amassed more than nine hits in a game, with Johnny Burnett holding that distinction. Kirby Puckett is the
only player to collect six hits in both a nine - inning and an extra-inning game.
</item 9>

<item 10>
Ichiro Suzuki
Ichiro Suzuki / ˈiːtʃɪroʊ suːˈzuːki / (鈴木一朗, Suzuki Ichirō, born October 22, 1973), often referred to mononymously as Ichiro (イチロー, Ichirō), is a Japanese
professional baseball outfielder. With 27 seasons combined in top - level professional leagues, he spent the bulk of his career with two teams: nine seasons
with the Orix Blue Wave of Nippon Professional Baseball (NPB) in Japan, where he began his career, and 12 with the Seattle Mariners of Major League Baseball
(MLB) in the United States. After playing for the Mariners, he played two and a half seasons in MLB with the New York Yankees before signing with the Miami
Marlins. Ichiro played three seasons with the Marlins before returning to the Mariners in 2018. Ichiro established a number of batting records, including MLB's
single - season record for hits with 262. He achieved 10 consecutive 200 - hit seasons, the longest streak by any player in history.
</item 10>

<item 11>
List of Major League Baseball longest winning streaks
The 1916 New York Giants hold the record for the longest unbeaten streak in MLB history at 26, with a tie in - between the 14th and 15th win. The record for the
longest winning streak by an American League team is held by the 2017 Cleveland Indians at 22. The Chicago Cubs franchise has won 21 games twice, once in 1880
when they were the Chicago White Stockings and once in 1935.
</item 11>

<item 12>
List of Major League Baseball single-game grand slam leaders
Every team which had a player hit two grand slams won their milestone games. These games have resulted in other single - game MLB records being set due to the
extreme offensive performance. Lazzeri, for example, proceeded to hit a third home run in the game and finished with a total of eleven runs batted in, an
American League record. Fernando Tatís became the only player to hit two grand slams in the same inning, when he attained the milestone, slugging two in the
third inning for the St. Louis Cardinals on April 23, 1999. In achieving the feat, he also set a new major league record with eight runs batted in a single
inning.
</item 12>

<item 13>
2003 World Series
The 2003 World Series was the championship series of Major League Baseball's (MLB) 2003 season. The 99th edition of the World Series, it was a best - of - seven
playoff between the National League (NL) champion Florida Marlins and the American League (AL) champion New York Yankees; the Marlins defeated the heavily
favored Yankees, four games to two. The series was played from October 18 -- 25, 2003. This is the most recent Series in which the losing team outscored the
winning team; the Yankees lost, despite outscoring the Marlins 21 -- 17 in the Series. This was the Marlins' second World Series championship win, having won
their first in 1997. As of 2017, this is the Marlins' last appearance not only in the World Series, but in the postseason at all.
</item 13>

<item 14>
Tony Peña
410 Teams As player Pittsburgh Pirates (1980 -- 1986) St. Louis Cardinals (1987 -- 1989) Boston Red Sox (1990 -- 1993) Cleveland Indians (1994 -- 1996) Chicago
White Sox (1997) Houston Astros (1997) As manager Kansas City Royals (2002 -- 2005) As coach New York Yankees (2006 -- 2017) Career highlights and awards 5 ×
All - Star (1982, 1984 -- 1986, 1989) World Series champion (2009) 4 × Gold Glove Award (1983 -- 1985, 1991) AL Manager of the Year (2003) Member of the
Caribbean Baseball Hall of Fame Induction 2016
</item 14>

<item 15>
Billy Williams
Billy Williams Williams in 2013 Left fielder Born: (1938 - 06 - 15) June 15, 1938 (age 80) Whistler, Alabama Batted: Left Threw: Right MLB debut August 6, 1959,
for the Chicago Cubs Last MLB appearance October 2, 1976, for the Oakland Athletics MLB statistics Batting average. 290 Hits 2,711 Home runs 426 Runs batted in
1,475 Teams Chicago Cubs (1959 -- 1974) Oakland Athletics (1975 -- 1976) Career highlights and awards 6 × All - Star (19622, 1964, 1965, 1968, 1972, 1973) NL
Rookie of the Year (1961) NL batting champion (1972) Chicago Cubs # 26 retired Member of the National Baseball Hall of Fame Induction Vote 85.71% (sixth ballot)
</item 15>

<item 16>
Baseball uniform
In 1916, the Cleveland Indians became the first team to add numbers on their uniforms, positioned on the left sleeve of the home uniforms only. (Okkonen, p. 36,
p. 120) In 1929, numbers were first added on the backs of uniforms by the New York Yankees and the Cleveland Indians. By 1932, all major league baseball teams
had numbers on their players' uniforms. The Brooklyn Dodgers, in 1952, became the first baseball team to add numbers to the fronts of their uniforms. In 1960,
the Chicago White Sox were the first team to place players' names on the back of their jerseys, doing so on their road jerseys; within a few years, this
practice became almost universal in MLB, though to this day the Yankees only wear names on their uniforms for Players Weekend, a yearly event where alternate
uniforms with nicknames are used.
</item 16>

<item 17>
Cleveland Indians
The Cleveland Indians are an American professional baseball team based in Cleveland, Ohio. The Indians compete in Major League Baseball (MLB) as a member club
of the American League (AL) Central division. Since , they have played at Progressive Field. The team's spring training facility is at Goodyear Ballpark in
Goodyear, Arizona. Since their establishment as a major league franchise in 1901, the Indians have won two World Series championships: in 1920 and 1948, along
with 10 Central Division titles and six American League pennants. The Indians' current World Series championship drought is the longest active drought among all
30 current Major League teams.
</item 17>

<item 18>
Little League Baseball
1971: The aluminum baseball bat is first used. It was partly developed by Little League Baseball. Lloyd McClendon of Gary, Indiana, dominates the Little League
World Series, hitting five home runs in five at - bats. He later played in the Major Leagues and become the first Little League graduate to manage an MLB club
with the Pittsburgh Pirates.
</item 18>

<item 19>
List of Major League Baseball all-time leaders in home runs by pitchers
Wes Ferrell holds the all - time Major League Baseball record for home runs hit while playing the position of pitcher. He hit 37 as a pitcher. Baseball Hall of
Famers Bob Lemon and Warren Spahn are tied for second with 35 career home runs apiece. Red Ruffing, Earl Wilson, and Don Drysdale are the only other pitchers to
hit at least 25 home runs. Jack Stivetts hit a total of 35 home runs in his playing career, 21 as a pitcher.
</item 19>

<item 20>
Lowell Palmer
Lowell Raymond Palmer (born August 18, 1947 in Sacramento, California) is a retired American Major League Baseball pitcher. The right-hander was drafted by the
Philadelphia Phillies in the 1st round (6th pick) of the 1966 amateur draft (Secondary Phase). He played for the Phillies (1969–1971), St. Louis Cardinals
(1972), Cleveland Indians (1972), and San Diego Padres (1974). Palmer was called up to the Phillies after posting a 36–17 record in 3 minor league seasons, with
534 strikeouts in 516 innings pitched, and made his major league debut on June 21, 1969.
</item 20>

<item 21>
List of Major League Baseball career on-base percentage leaders
Barry Bonds led the National League (NL) in ten seasons, a NL record. Williams also posted the then - highest single - season on - base percentage of. 5528 in
1941, a record that stood for 61 years until Bonds broke it with a. 5817 OBP in 2002. Bonds broke his own record in 2004, setting the current single - season
mark of. 6094.
</item 21>

<item 22>
Tim Scott (baseball)
Drafted by the Los Angeles Dodgers in the 2nd round of the 1984 MLB amateur draft, Scott made his Major League Baseball debut with the San Diego Padres on June
25, 1991. His final game in the major leagues came on July 2, 1997. His first professional season was in 1984, playing for Los Angeles' rookie league Great
Falls Dodgers. He played his last professional season in 2001, playing for the New York Yankees' Triple-A Columbus Clippers.
</item 22>

<item 23>
List of Major League Baseball single-game home run leaders
Writers of Sporting News described hitting four home runs in a single Major League Baseball (MLB) game as ``baseball's greatest single - game accomplishment ''.
Eighteen players have accomplished the feat to date, the most recent being J.D. Martinez of the Arizona Diamondbacks on September 4, 2017 against the Los
Angeles Dodgers. No player has done this more than once in his career and no player has ever hit more than four in a game. Bobby Lowe was the first to hit four
home runs in a single game, doing so on May 30, 1894. Fans were reportedly so excited that they threw $160 in silver coins ($4,400 today) onto the field after
his fourth home run.
</item 23>

<item 24>
Chicago Cubs
Hack Wilson set a record of 56 home-runs and 190 runs-batted-in in 1930, breaking Lou Gehrig's MLB record of 176 RBI. (In 1999, a long-lost extra RBI mistakenly
credited to Charlie Grimm had been found by Cooperstown researcher Cliff Kachline and verified by historian Jerome Holtzman, increasing the record number to
191.) As of 2014 the record still stands, with no serious threats coming since Gehrig (184) and Hank Greenberg (183) in the same era. The closest anyone has
come to the mark in the last 75 years was Manny Ramirez's 165 RBI in 1999. In addition to the RBI record, Wilson 56 home-runs stood as the National League
record until 1998, when Sammy Sosa and Mark McGwire hit 66 and 70, respectively. Wilson was named "Most Useful" player that year by the Baseball Writers'
Association of America, as the official N.L. Most Valuable Player Award was not awarded until the next season.
</item 24>

<item 25>
Bottom of the 9th '99
Baltimore Orioles center fielder Brady Anderson is featured on the cover. "Bottom of the 9th '99" does not have a Major League Baseball license, but it is
endorsed by the Major League Baseball Players Association. This game has the 1998 opening day rosters with over 700 players. This game has six playing modes:
exhibition, season, training, trade, statistics, and scenario mode.
</item 25>

<item 26>
1999 Major League Baseball draft
Pick Player Team Position School Josh Hamilton Tampa Bay Devil Rays OF Athens Drive HS (Raleigh, North Carolina) Josh Beckett Florida Marlins Spring HS (Spring,
Texas) Eric Munson Detroit Tigers University of Southern California Corey Myers Arizona Diamondbacks SS Desert Vista HS (Phoenix, Arizona) 5 B.J. Garbe
Minnesota Twins OF, P Moses Lake HS (Moses Lake, Washington) 6 Josh Girdley Montreal Expos Jasper HS (Jasper, Texas) 7 Kyle Snyder Kansas City Royals University
of North Carolina 8 Bobby Bradley Pittsburgh Pirates Wellington Community HS (Wellington, Florida) 9 Barry Zito Oakland Athletics University of Southern
California 10 Ben Sheets Milwaukee Brewers Northeast Louisiana University 11 Ryan Christianson Seattle Mariners Arlington HS (Riverside, California) 12 Brett
Myers Philadelphia Phillies Englewood Senior HS (Jacksonville, Florida) 13 Mike Paradis Baltimore Orioles Clemson University 14 Ty Howington Cincinnati Reds
Hudson's Bay HS (Vancouver, Washington) 15 Jason Stumm Chicago White Sox Centralia HS (Centralia, Washington) 16 Jason Jennings Colorado Rockies Baylor
University 17 Rick Asadoorian Boston Red Sox OF Northbridge HS (Whitinsville,
</item 26>

<item 27>
Great American Ball Park
Statistic Player (s) / Team First game vs. Pittsburgh Pirates First hit Ken Griffey Jr. (a double) First home run Reggie Sanders, Pirates First Reds home run
Austin Kearns, later in the same game First ceremonial first pitch George H.W. Bush First at - bat Kenny Lofton (a ground out)
</item 27>

<item 28>
List of Major League Baseball career on-base percentage leaders
In baseball statistics, on - base percentage (OBP) is a measure of how often a batter reaches base for any reason other than a fielding error, fielder's choice,
dropped or uncaught third strike, fielder's obstruction, or catcher's interference. OBP is calculated in Major League Baseball (MLB) by dividing the sum of
hits, walks, and times hit by a pitch by the sum of at - bats, walks, times hit by pitch and sacrifice flies. A hitter with a. 400 on - base percentage is
considered to be great and rare; only 55 players in MLB history with at least 3,000 career plate appearances (PA) have maintained such an OBP. Left fielder Ted
Williams, who played 19 seasons for the Boston Red Sox, has the highest career on - base percentage,. 4817, in MLB history. Williams led the American League
(AL) in on - base percentage in twelve seasons, the most such seasons for any player in the major leagues. Barry Bonds led the National League (NL) in ten
seasons, a NL record.
</item 28>

<item 29>
Kevin Brown (catcher)
Kevin Lee Brown (born April 21, 1973) is a former Major League Baseball catcher who spent parts of seven seasons ( to ) with four MLB teams but who never got
into more than a handful of MLB games each season except for with the Toronto Blue Jays, for whom he played 52 games that season. He finished his career with a
.254 batting average with a .311 on base average and .450 slugging percentage in 85 games.
</item 29>

<item 30>
Home run
Other legendary home run hitters include Jimmie Foxx, Mel Ott, Ted Williams, Mickey Mantle (who on September 10, 1960, mythically hit ``the longest home run
ever ''at an estimated distance of 643 feet (196 m), although this was measured after the ball stopped rolling), Reggie Jackson, Harmon Killebrew, Ernie Banks,
Mike Schmidt, Dave Kingman, Sammy Sosa (who hit 60 or more home runs in a season 3 times), Ken Griffey, Jr. and Eddie Mathews. In 1987, Joey Meyer of the Denver
Zephyrs hit the longest verifiable home run in professional baseball history. The home run was measured at a distance of 582 feet (177 m) and was hit inside
Denver's Mile High Stadium. Major League Baseball's longest verifiable home run distance is about 575 feet (175 m), by Babe Ruth, to straightaway center field
at Tiger Stadium (then called Navin Field and before the double - deck), which landed nearly across the intersection of Trumbull and Cherry.
</item 30>

<item 31>
Jorge Posada
Jorge Rafael Posada Villeta (born August 17, 1971) is a Puerto Rican former professional baseball catcher who played 17 seasons in Major League Baseball (MLB)
for the New York Yankees. Posada produced strong offensive numbers for his position, recording a .273 batting average, 275 home runs, and 1,065 runs batted in
(RBIs) during his career. A switch hitter, Posada was a five-time All-Star, won five Silver Slugger Awards, and was on the roster for four World Series
championship teams.
</item 31>

<item 32>
Stan Pawloski
Stanley Walter Pawloski (born September 6, 1931 in Wanamie, Pennsylvania) is an American former Major League Baseball second baseman who played in two games for
the Cleveland Indians during the 1955 season. Pawloski threw and batted right-handed, stood tall and weighed .
</item 32>

<item 33>
Jacoby Ellsbury
Jacoby Ellsbury Ellsbury with the Yankees in 2014 New York Yankees -- No. 22 Center fielder Born: (1983 - 09 - 11) September 11, 1983 (age 34) Madras, Oregon
Bats: Left Throws: Left MLB debut June 30, 2007, for the Boston Red Sox MLB statistics (through 2017 season) Batting average. 284 Home runs 104 Runs batted in
512 Stolen bases 343 Teams Boston Red Sox (2007 -- 2013) New York Yankees (2014 -- 2017) Career highlights and awards 2 × World Series champion (2007, 2013) All
- Star (2011) Gold Glove Award (2011) Silver Slugger Award (2011) AL Comeback Player of the Year (2011) 3 × AL stolen base leader (2008, 2009, 2013) 30 -- 30
club (2011)
</item 33>

<item 34>
Jim Wilson (first baseman)
He was released by the Indians following the 1986 season. After a brief tour in the Minnesota Twins organization, Wilson signed as a free agent with the Seattle
Mariners on March 1, 1988, playing five games for them in the 1989 season.
</item 34>

<item 35>
Mike Trout
He started his professional career in 2009 playing for the Arizona Angels of the rookie - level Arizona League, hitting. 360 with a. 418 OBP and. 506 SLG with
one home run, 25 runs batted in (RBIs), and 13 stolen bases in 187 plate appearances over 39 games. He was beaten out in being named AZL Most Valuable Player by
Cody Decker. He finished the season playing for the Cedar Rapids Kernels of the Class A Midwest League, hitting. 267 over 20 plate appearances in five games.
</item 35>

<item 36>
Chicago Cubs
Near the end of the first decade of the double-Bills' guidance, the Cubs won the NL pennant in 1929 and then achieved the unusual feat of winning a pennant
every three years, following up the 1929 flag with league titles in 1932, 1935, and 1938. Unfortunately, their success did not extend to the Fall Classic, as
they fell to their AL rivals each time. The '32 series against the Yankees featured Babe Ruth's "called shot" at Wrigley Field in Game 3. There were some
historic moments for the Cubs as well; In 1930, Hack Wilson, one of the top home run hitters in the game, had one of the most impressive seasons in MLB history,
hitting 56 home runs and establishing the current runs-batted-in record of 191. That 1930 club, which boasted six eventual Hall of Famers (Wilson, Gabby
Hartnett, Rogers Hornsby, George "High Pockets" Kelly, Kiki Cuyler and manager Joe McCarthy) established the current team batting average record of .309.
</item 36>

<item 37>
Winning streak
The longest winning streak in Major League Baseball that does not include a tie is 22 games, achieved by the Cleveland Indians in 2017, which is also the
longest winning streak in the American League. The National League record for consecutive wins without a tie is 21 games, by the 1935 Chicago Cubs.
</item 37>

<item 38>
Batting average
Career records for batting average are usually subject to a minimum qualification of 20 innings played or completed, in order to exclude batsmen who have not
played enough games for their skill to be reliably assessed. Under this qualification, the highest Test batting average belongs to Australia's Sir Donald
Bradman, with 99.94. Given that a career batting average over 50 is exceptional, and that only four other players have averages over 60, this is an outstanding
statistic. The fact that Bradman's average is so far above that of any other cricketer has led several statisticians to argue that, statistically at least, he
was the greatest sportsman in any sport. As at 21 October 2016, Adam Voges of Australia has recorded an average of 72.75 from 27 innings played, but only 20
innings completed.
</item 38>

<item 39>
Johnson Fry
Johnson Fry (November 21, 1901 – April 7, 1959), nicknamed "Jay", was a Major League Baseball pitcher who played with the Cleveland Indians for one season. He
pitched in one game during the 1923 Cleveland Indians season on August 24, 1923. A single in his only at-bat left him with a rare MLB career batting average of
1.000.
</item 39>

<item 40>
Elston Howard
Elston Howard Catcher / Left fielder Born: (1929 - 02 - 23) February 23, 1929 St. Louis, Missouri Died: December 14, 1980 (1980 - 12 - 14) (aged 51) New York
City, New York Batted: Right Threw: Right MLB debut April 14, 1955, for the New York Yankees Last MLB appearance September 29, 1968, for the Boston Red Sox MLB
statistics Batting average. 274 Home runs 167 Runs batted in 762 Teams As player New York Yankees (1955 -- 1967) Boston Red Sox (1967 -- 1968) As coach New York
Yankees (1969 -- 1979) Career highlights and awards 12 × All - Star (1957, 1958, 19592 -- 1965) 6 × World Series champion (1956, 1958, 1961, 1962, 1977, 1978)
AL MVP (1963) 2 × Gold Glove Award (1963, 1964) New York Yankees # 32 retired
</item 40>

<item 41>
Baseball in Japan
The first Japanese professional league was formed in 1936, and by 1950 had grown big enough to divide into two leagues, known as Nippon Professional Baseball
(NPB). (It is called Puro Yakyū (プロ野球), which simply is a translation of professional baseball.) The Central League included the established teams, and the
Pacific League was made up of new teams and players. The Pacific League uses the designated hitter style of play. The pro baseball season is eight months long
with games beginning in April. Teams play 144 games (as compared to the 162 games of the American major league teams), followed by a playoff system, culminating
in a championship held in October, known as the Japan Series.
</item 41>

<item 42>
List of Major League Baseball career strikeouts by batters leaders
Reggie Jackson holds the record for the most career strikeouts by a batter with 2,597. Jim Thome (2,548), Adam Dunn (2,379), Sammy Sosa (2,306), Alex Rodriguez
(2,287) and Andres Galarraga (2,003) are the only other hitters to strikeout over 2,000 times.
</item 42>

<item 43>
Brandon Phillips
Brandon Phillips Phillips in 2011 Free agent Second baseman Born: (1981 - 06 - 28) June 28, 1981 (age 37) Raleigh, North Carolina Bats: Right Throws: Right MLB
debut September 13, 2002, for the Cleveland Indians MLB statistics (through September 5, 2018) Batting average. 275 Hits 2,029 Home runs 211 Runs batted in 951
Stolen bases 209 Runs 1,004 Teams Cleveland Indians (2002 -- 2005) Cincinnati Reds (2006 -- 2016) Atlanta Braves (2017) Los Angeles Angels (2017) Boston Red Sox
(2018) Career highlights and awards World Series champion (2018) 3 × All - Star (2010, 2011, 2013) 4 × Gold Glove Award (2008, 2010, 2011, 2013) Silver Slugger
Award (2011) Fielding Bible Award (2008) 30 -- 30 club (2007)
</item 43>

<item 44>
Josh Anderson (baseball)
Joshua Aaron Anderson (born August 10, 1982) is an American retired Major League Baseball (MLB) outfielder. He played college baseball at Eastern Kentucky
University and was drafted in the 4th round of the 2003 Major League Baseball Draft by the Houston Astros.
</item 44>

<item 45>
Major League Baseball All-Star Game Most Valuable Player Award
As of 2018, NL players have won the award 27 times (including one award shared by two players), and American League (AL) players have won 30 times. Baltimore
Orioles players have won the most awards for a single franchise (with six); players from the Cincinnati Reds, Los Angeles Dodgers and San Francisco Giants are
tied for the most in the NL with five each. Five players have won the award twice: Willie Mays (1963, 1968), Steve Garvey (1974, 1978), Gary Carter (1981,
1984), Cal Ripken, Jr. (1991, 2001), and Mike Trout (2014, 2015). The award has been shared by multiple players once; Bill Madlock and Jon Matlack shared the
award in 1975. Two players have won the award for a game in which their league lost: Brooks Robinson in 1966 and Carl Yastrzemski in 1970. One pair of awardees
were father and son (Ken Griffey Sr. and Ken Griffey Jr.
</item 45>

<item 46>
Derek Jeter
310 Hits 3,465 Home runs 260 Runs batted in 1,311 Teams New York Yankees (1995 -- 2014) Career highlights and awards 14 × All - Star (1998 -- 2002, 2004, 2006
-- 2012, 2014) 5 × World Series champion (1996, 1998 -- 2000, 2009) World Series MVP (2000) AL Rookie of the Year (1996) 5 × Gold Glove Award (2004 -- 2006,
2009 -- 2010) 5 × Silver Slugger Award (2006 -- 2009, 2012) 2 × AL Hank Aaron Award (2006, 2009) Roberto Clemente Award (2009) New York Yankees No. 2 retired
New York Yankees captain (2003 -- 2014)
</item 46>

<item 47>
Loren Babe
The native of Pisgah, Iowa, was first signed by the New York Yankees in 1945 and was a longtime player and manager in the Bombers' minor league organization.
During his two seasons in Major League Baseball, he played for the Yankees and the Philadelphia Athletics. He was traded back to the Yankees after the 1953
season but did not play another major league game. He registered 85 hits in 382 at bats, yielding a .223 batting average. He batted left-handed, threw
right-handed, stood tall and weighed .
</item 47>

<item 48>
John Wehner
John Wehner Utility player Born: (1967 - 06 - 29) June 29, 1967 (age 50) Pittsburgh, Pennsylvania Batted: Right Threw: Right MLB debut July 17, 1991, for the
Pittsburgh Pirates Last MLB appearance July 27, 2001, for the Pittsburgh Pirates MLB statistics Batting average. 249 Home runs Runs batted in 54 Teams
Pittsburgh Pirates (1991 -- 1996) Florida Marlins (1997 -- 1998) Pittsburgh Pirates (1999 -- 2001) Career highlights and awards World Series Championship (1997)
Hit the final home run and recorded the final out in Three Rivers Stadium MLB record 99 consecutive games without an error at 3rd base
</item 48>

<item 49>
Yankee Stadium
Before the official Opening Day against the Cleveland Indians on April 16, 2009, the Yankees hosted a two - game exhibition series at the stadium in early April
against the Chicago Cubs. Grady Sizemore of the Indians was the first player to hit a grand slam off of Yankee pitcher Dámaso Marte. The Indians and 2008 Cy
Young Award winner Cliff Lee spoiled the opening of the new stadium by winning 10 -- 2. Before the Yankees went to bat for the first time, the bat that Babe
Ruth used to hit his first home run at the old Yankee Stadium in 1923 was placed momentarily on home plate. Jorge Posada hit the first Yankee home run in the
new ballpark hitting his off Lee in the same game. Russell Branyan, while playing for the Seattle Mariners, was the first player to hit a home run off of the
Mohegan Sun Restaurant in center field.
</item 49>

<item 50>
Aroldis Chapman
Aroldis Chapman Chapman pitching for the New York Yankees in 2016 New York Yankees -- No. 54 Relief pitcher Born: (1988 - 02 - 28) February 28, 1988 (age 30)
Holguín Province, Cuba Bats: Left Throws: Left MLB debut August 31, 2010, for the Cincinnati Reds MLB statistics (through August 14, 2018) Win -- loss record 30
-- 24 Earned run average 2.20 Strikeouts 789 Saves 235 WHIP 1.01 Teams Cincinnati Reds (2010 -- 2015) New York Yankees (2016) Chicago Cubs (2016) New York
Yankees (2017 -- present) Career highlights and awards 5 × All - Star (2012 -- 2015, 2018) World Series champion (2016) MLB records Fastest pitch in MLB history
-- 105.1 miles per hour (169.1 km / h) Fastest MLB pitcher to reach 500 strikeouts Medals (hide) Men's Baseball Representing Cuba Pan American Games 2007 Rio de
Janeiro Team Baseball World Cup 2007 Taipei Team
</item 50>
=== END ITEM id=8234417ae06336fd ===
