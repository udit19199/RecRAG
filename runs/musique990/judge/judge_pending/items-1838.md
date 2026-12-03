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

This file has 6 items.

=== ITEM id=2e0ef86013aca714 ===
Gold sentences and facts:
Sentence 0: The Minikahda Club is a golf club and course located in southwest Minneapolis, Minnesota, just west of Lake Calhoun. The course hosted the U.S. Open in 1916, the U.S. Amateur in 1927, and the Walker Cup in 1957.
  Fact 0.0: The Minikahda Club is a golf club and course.
  Fact 0.1: The Minikahda Club is located in southwest Minneapolis, Minnesota, just west of Lake Calhoun.
  Fact 0.2: The Minikahda course hosted the U.S. Open in 1916.
  Fact 0.3: The Minikahda course hosted the U.S. Amateur in 1927.
  Fact 0.4: The Minikahda course hosted the Walker Cup in 1957.
Sentence 1: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 1.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 1.1: Minneapolis lies just north of the river's confluence with the Minnesota River.
  Fact 1.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 1.3: Minneapolis is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls.
  Fact 1.4: Many of Minneapolis's lakes and waterways are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 1.5: Minneapolis was once the world's flour milling capital.
  Fact 1.6: Minneapolis was a hub for timber.
  Fact 1.7: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 1.8: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 1.9: The Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 1.10: As an integral link to the global economy, Minneapolis is categorized as a global city.
Sentence 2: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 2.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 2.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 2.2: The Mississippi River flows entirely in the United States.
  Fact 2.3: The Mississippi River's drainage basin reaches into Canada.
  Fact 2.4: The Mississippi River rises in northern Minnesota.
  Fact 2.5: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico.
  Fact 2.6: The Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces.
  Fact 2.7: The Mississippi's watershed lies between the Rocky and Appalachian Mountains.
  Fact 2.8: The Mississippi River ranks as the fourth-longest river in the world.
  Fact 2.9: The Mississippi River ranks as the fifteenth-largest river in the world by discharge.
  Fact 2.10: The Mississippi River either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.

Retrieved items:
<item 1>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf's basin is roughly oval and is approximately 810 nautical
miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida Straits
between the U.S. and Cuba, and with the Caribbean (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and Cuba. With the
narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km (615,000 sq mi).
Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion Imperial gallons,
660 quadrillion US gallons, 2.5 million km or 600,000 cu mi).
</item 1>

<item 2>
Gulf of Mexico
The Gulf of Mexico (Spanish: Golfo de México) is an ocean basin and a marginal sea of the Atlantic Ocean,  largely surrounded by the North American continent.
It is bounded on the northeast, north and northwest by the Gulf Coast of the United States, on the southwest and south by Mexico, and on the southeast by Cuba.
The U.S. states of Texas, Louisiana, Mississippi, Alabama, and Florida border the Gulf on the north, which are often referred to as the "Third Coast", in
comparison with the U.S. Atlantic and Pacific coasts.
</item 2>

<item 3>
Mexico Beach, Florida
Mexico Beach is a city in Bay County, Florida, United States. It is located southeast of Panama City. The population was 1,072 at the 2010 census. The community
was extensively damaged by Hurricane Michael on October 10, 2018. The Federal Emergency Management Agency (FEMA) declared the community "wiped out" in the
aftermath of the hurricane's devastating impact.
</item 3>

<item 4>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 4>

<item 5>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 5>

<item 6>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 6>

<item 7>
WaterColor, Florida
WaterColor is an unincorporated master-planned community located in Seagrove Beach on the Northwest Gulf Coast of Florida, United States near Destin. This
Southern resort and residential community was planned by Cooper, Robertson & Partners, under the direction of The St. Joe Company. The St. Joe Company has owned
the land since 1927. WaterColor is located in Walton County.
</item 7>

<item 8>
Cedar Bayou
Cedar Bayou is a salt water channel on the Texas coast that separates San Jose Island from Matagorda Island. The pass serves as a water exchange between the
Gulf of Mexico and the San Antonio, Matagorda and Aransas Bay systems.
</item 8>

<item 9>
Black Lake (Michigan)
Black Lake is located in Cheboygan and Presque Isle counties in northern Michigan, United States. With a surface area of , it is the seventh largest inland lake
in Michigan. The largest body of water in the Black River watershed, it drains through the Lower Black and Cheboygan rivers into Lake Huron. Black Lake is a
summer destination for many families from the suburban Detroit area and from other nearby states as well as residents of the neighboring town of Onaway.
</item 9>

<item 10>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf of Mexico basin is roughly oval and is approximately 810
nautical miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida
Straits between the U.S. and Cuba, and with the Caribbean Sea (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and
Cuba. With the narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km
(615,000 sq mi). Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion
Imperial gallons, 660 quadrillion US gallons, 2.5 million km or 600,000 cu mi). The Gulf of Mexico is one of the most important offshore petroleum production
regions in the world, comprising one - sixth of the United States' total production.
</item 10>

<item 11>
Irish Channel, New Orleans
Irish Channel (French: "Manche irlandaise", Irish: "Cainéal na hÉireann") is a neighborhood of the city of New Orleans. A subdistrict of the Central City/Garden
District Area, its boundaries as defined by the New Orleans City Planning Commission are: Magazine Street to the north, First Street to the east, the
Mississippi River to the south and Toledano Street to the west.
</item 11>

<item 12>
Staaten River
The river rises of the western slopes of the Great Dividing Range approximately west of Cairns. The river flows generally northwest to the Staaten River
National Park and then west, joined by eleven minor tributaries before reaching its mouth and emptying into the Gulf of Carpentaria. From source to mouth the
river's waters overflow into intertwining lagoons that create an enormous wetland sanctuary for a vast array of unique wildlife and plants. When the rains of
the wet season cease, the Staaten River retreats from the floodplains and wetlands and becomes little more than a thread trickling down wide sand banks and a
string of important lagoon refuges. The river descends over its course.
</item 12>

<item 13>
Southern Yacht Club
The Southern Yacht Club is located in New Orleans, Louisiana's West End neighborhood, on the shores of Lake Pontchartrain. Established on July 21, 1849, it is
the second oldest yacht club in the United States and a founding member of the Gulf Yachting Association.
</item 13>

<item 14>
Miami
The government of the City of Miami (proper) uses the mayor-commissioner type of system. The city commission consists of five commissioners which are elected
from single member districts. The city commission constitutes the governing body with powers to pass ordinances, adopt regulations, and exercise all powers
conferred upon the city in the city charter. The mayor is elected at large and appoints a city manager. The City of Miami is governed by Mayor Tomás Regalado
and 5 City commissioners which oversee the five districts in the City. The commission's regular meetings are held at Miami City Hall, which is located at 3500
Pan American Drive on Dinner Key in the neighborhood of Coconut Grove .
</item 14>

<item 15>
Lake Michigan–Huron
Lake Michigan -- Huron (also Huron -- Michigan) is the combined waters of Lake Michigan and Lake Huron, which are joined through the 5 - mile (8.0 km) wide, 20
- fathom (120 ft; 37 m) deep, open - water Straits of Mackinac. Huron and Michigan are hydrologically a single lake because the flow of water through the
straits keeps their water levels in near - equilibrium. (Although the flow is generally eastward, the water moves in either direction depending on local
conditions.) Combined, Lake Michigan -- Huron is the largest fresh water lake by area in the world. If Lake Huron and Lake Michigan are considered two separate
lakes, Lake Superior is larger than either.
</item 15>

<item 16>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 16>

<item 17>
Mexico City
The city grew as the population did, coming up against the lake's waters. As the depth of the lake water fluctuated, Mexico City was subject to periodic
flooding. A major labor draft, the desagüe, compelled thousands of Indians over the colonial period to work on infrastructure to prevent flooding. Floods were
not only an inconvenience but also a health hazard, since during flood periods human waste polluted the city's streets. By draining the area, the mosquito
population dropped as did the frequency of the diseases they spread. However, draining the wetlands also changed the habitat for fish and birds and the areas
accessible for Indian cultivation close to the capital.
</item 17>

<item 18>
Miami
Miami is a major center, and a leader in finance, commerce, culture, media, entertainment, the arts, and international trade. In 2012, Miami was classified as
an Alpha−World City in the World Cities Study Group's inventory. In 2010, Miami ranked seventh in the United States in terms of finance, commerce, culture,
entertainment, fashion, education, and other sectors. It ranked 33rd among global cities. In 2008, Forbes magazine ranked Miami "America's Cleanest City", for
its year-round good air quality, vast green spaces, clean drinking water, clean streets, and city-wide recycling programs. According to a 2009 UBS study of 73
world cities, Miami was ranked as the richest city in the United States, and the world's fifth-richest city in terms of purchasing power. Miami is nicknamed the
"Capital of Latin America", is the second largest U.S. city with a Spanish-speaking majority, and the largest city with a Cuban-American plurality.
</item 18>

<item 19>
Oklahoma City
The city is roughly bisected by the North Canadian River (recently renamed the Oklahoma River inside city limits). The North Canadian once had sufficient flow
to flood every year, wreaking destruction on surrounding areas, including the central business district and the original Oklahoma City Zoo. In the 1940s, a dam
was built on the river to manage the flood control and reduced its level. In the 1990s, as part of the citywide revitalization project known as MAPS, the city
built a series of low-water dams, returning water to the portion of the river flowing near downtown. The city has three large lakes: Lake Hefner and Lake
Overholser, in the northwestern quarter of the city; and the largest, Lake Stanley Draper, in the sparsely populated far southeast portion of the city.
</item 19>

<item 20>
The Minikahda Club
The Minikahda Club is a golf club and course located in southwest Minneapolis, Minnesota, just west of Lake Calhoun. The course hosted the U.S. Open in 1916,
the U.S. Amateur in 1927, and the Walker Cup in 1957.
</item 20>
=== END ITEM id=2e0ef86013aca714 ===

=== ITEM id=9a2d067fafec7523 ===
Gold sentences and facts:
Sentence 0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career victory for Indy legend Mario Andretti (1993).
  Fact 0.0: After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016.
  Fact 0.1: The revived race was held on Saturday night under the lights.
  Fact 0.2: Phoenix is long considered a popular Indy car track.
  Fact 0.3: Phoenix has a rich history of open wheel races.
  Fact 0.4: Phoenix hosted a spectacular crash involving Johnny Rutherford in 1980.
  Fact 0.5: Phoenix hosted the final career victory for Indy legend Mario Andretti in 1993.
Sentence 1: Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the 50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
  Fact 1.0: Arizona is a state in the southwestern region of the United States.
  Fact 1.1: Arizona's Navajo name is Hoozdo Hahoodzo.
  Fact 1.2: Arizona's O'odham name is Ali sonak.
  Fact 1.3: Arizona is part of the Western and the Mountain states.
  Fact 1.4: Arizona is the sixth largest of the 50 states.
  Fact 1.5: Arizona is the 14th most populous of the 50 states.
  Fact 1.6: Arizona's capital and largest city is Phoenix.
  Fact 1.7: Arizona shares the Four Corners region with Utah, Colorado, and New Mexico.
  Fact 1.8: Arizona's other neighboring states are Nevada and California to the west.
  Fact 1.9: Arizona's other neighboring states are the Mexican states of Sonora and Baja California to the south and southwest.
Sentence 2: Charles Mingus was born in Nogales, Arizona. His father, Charles Mingus Sr., was a sergeant in the U.S. Army. Mingus was largely raised in the Watts area of Los Angeles. His maternal grandfather was a Chinese British subject from Hong Kong, and his maternal grandmother was an African-American from the southern United States. Mingus was the third great-grandson of the family's founding patriarch who was, by most accounts, a German immigrant. His ancestors included German American, African American, and Native American.
  Fact 2.0: Charles Mingus was born in Nogales, Arizona.
  Fact 2.1: Charles Mingus's father, Charles Mingus Sr., was a sergeant in the U.S. Army.
  Fact 2.2: Charles Mingus was largely raised in the Watts area of Los Angeles.
  Fact 2.3: Mingus's maternal grandfather was a Chinese British subject from Hong Kong.
  Fact 2.4: Mingus's maternal grandmother was an African-American from the southern United States.
  Fact 2.5: Mingus was the third great-grandson of the family's founding patriarch.
  Fact 2.6: The family's founding patriarch was, by most accounts, a German immigrant.
  Fact 2.7: Mingus's ancestors included German American, African American, and Native American people.
Sentence 3: Something Like a Bird is an album by Charles Mingus, released on the Atlantic label in 1981. The album reached a peak position of number 37 on the "Billboard" Jazz Albums chart. Mingus is featured as composer and director but does not actually play on this album as his ALS had progressed to the point where he was no longer able to do so. These were the last sessions of his own music he ever participated in, although he did attend one session for the partial collaboration with Joni Mitchell, Mingus before his death in January 1979.
  Fact 3.0: Something Like a Bird is an album by Charles Mingus.
  Fact 3.1: Something Like a Bird was released on the Atlantic label in 1981.
  Fact 3.2: Something Like a Bird reached a peak position of number 37 on the Billboard Jazz Albums chart.
  Fact 3.3: Mingus is featured as composer and director on Something Like a Bird.
  Fact 3.4: Mingus does not actually play on Something Like a Bird.
  Fact 3.5: Mingus's ALS had progressed to the point where he was no longer able to play.
  Fact 3.6: The Something Like a Bird sessions were the last sessions of Mingus's own music he ever participated in.
  Fact 3.7: Mingus attended one session for the partial collaboration with Joni Mitchell, before his death in January 1979.

Retrieved items:
<item 1>
Logan Gomez
Logan Gomez (born December 16, 1988) is an American race car driver from Crown Point, Indiana who most notably competed in the Firestone Indy Lights Series
(formerly the Indy Pro Series).
</item 1>

<item 2>
Indiana
Indiana  (listen) is a U.S. state in the Midwestern and Great Lakes regions of North America. Indiana is the 38th-largest by area and the 17th-most populous of
the 50 United States. Its capital and largest city is Indianapolis. Indiana was admitted to the United States as the 19th U.S. state on December 11, 1816.
Indiana borders Lake Michigan to the northwest, Michigan to the north, Ohio to the east, Kentucky to the south and southeast, and Illinois to the west.
</item 2>

<item 3>
The Definitive Collection (Eric Carmen album)
The Definitive Collection is a 1997 greatest hits compilation album of all the singles released by Cleveland, Ohio singer-songwriter Eric Carmen. It features
five hits by the Raspberries, a power pop group which he led in the early 1970s. It also contains his versions of two major hits which he wrote for Shaun
Cassidy, two popular songs from the movie "Dirty Dancing", and his greatest hit, "All By Myself".
</item 3>

<item 4>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 4>

<item 5>
2018 Indianapolis 500
On a restart on 194, Oriol Servià, Stefan Wilson, and Jack Harvey were all attempting to stretch their fuel to the finish, gambling on a late caution, and a
possible surprise victory. However, with four laps to go, both Wilson and Harvey were forced to pit for fuel, as was Servià a lap later. Will Power took the
lead and cruised to victory, having led 59 laps. Polesitter Ed Carpenter led 65 laps and finished second, his best - career Indy finish. 2016 winner Alexander
Rossi had an outstanding charge from 32nd to 4th, leading one lap during the race. Power became the first driver to win both the IndyCar Grand Prix and the
Indianapolis 500, as well as the first driver to sweep both in the same year.
</item 5>

<item 6>
1967 Italian Grand Prix
This race is considered one of Jim Clark's greatest performances in Formula One. He led the race until lap 12 when he picked up a puncture and lost an entire
lap. He then spent the next 48 laps recovering through the field, taking the lead on lap 60, and pulled away. But on the final lap, a faulty fuel pump allowed
Jack Brabham and Surtees to pass the Scotsman and finish first and second, with Surtees ahead by less than a car length at the line. This was the second victory
for the Honda F1 team, and the last for the factory team until Jenson Button won the 2006 Hungarian Grand Prix. Some fans and journalists still consider this
race to be, in terms of race action and excitement, the greatest Grand Prix of all time.
</item 6>

<item 7>
Something Like a Bird
Something Like a Bird is an album by Charles Mingus, released on the Atlantic label in 1981. The album reached a peak position of number 37 on the "Billboard"
Jazz Albums chart. Mingus is featured as composer and director but does not actually play on this album as his ALS had progressed to the point where he was no
longer able to do so. These were the last sessions of his own music he ever participated in, although he did attend one session for the partial collaboration
with Joni Mitchell, Mingus before his death in January 1979.
</item 7>

<item 8>
Desert Diamond West Valley Phoenix Grand Prix
After a hiatus of eleven years, the race was revived by the Verizon IndyCar Series in 2016. It was held on Saturday night under the lights. Long considered a
popular Indy car track, Phoenix has a rich history of open wheel races, including a spectacular crash involving Johnny Rutherford (1980), and the final career
victory for Indy legend Mario Andretti (1993).
</item 8>

<item 9>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 9>

<item 10>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 10>
=== END ITEM id=9a2d067fafec7523 ===

=== ITEM id=54bb8e183e1f301f ===
Gold sentences and facts:
Sentence 0: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July 15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth commission to be bilateral.
  Fact 0.0: The Indonesia-Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005.
  Fact 0.1: The commission was officially created to investigate acts of violence that occurred around the 1999 independence referendum held in East Timor.
  Fact 0.2: The commission sought to find the 'conclusive truth' behind the events.
  Fact 0.3: After private hearings and document reviews, the commission handed in its final report on July 15, 2008 to the presidents of both nations.
  Fact 0.4: The commission's final report was fully endorsed by Indonesian President Susilo Bambang Yudhoyono.
  Fact 0.5: The commission provided the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor.
  Fact 0.6: The commission is notable for being the first modern truth commission to be bilateral.
Sentence 1: Arisan! is a 2003 Indonesian film that has drawn more than 100,000 viewers. It is the first Indonesian film with a gay theme, and the first Indonesian film to use high-definition color enhancement. It uses a mixture of English, standard Indonesian and Jakartan slang. "Arisan!" became the second film in Indonesian film history to win all six major awards in Festival Film Indonesia (FFI), including Best Picture, Best Director, Best Actor, Best Actress, Best Supporting Actor, and Best Supporting Actress, after "Ibunda" in 1986. "Arisan!" was also the first film in Indonesian film history to include two men kissing, by the characters Sakti and Nino (Tora Sudiro and Surya Saputra). Because of this, the two won Best Actor and Best Supporting Actor at the Festival Film Indonesia (FFI).
  Fact 1.0: Arisan! is a 2003 Indonesian film.
  Fact 1.1: Arisan! has drawn more than 100,000 viewers.
  Fact 1.2: Arisan! is the first Indonesian film with a gay theme.
  Fact 1.3: Arisan! is the first Indonesian film to use high-definition color enhancement.
  Fact 1.4: Arisan! uses a mixture of English, standard Indonesian, and Jakartan slang.
  Fact 1.5: Arisan! became the second film in Indonesian film history to win all six major Festival Film Indonesia (FFI) awards.
  Fact 1.6: The six major FFI awards are Best Picture, Best Director, Best Actor, Best Actress, Best Supporting Actor, and Best Supporting Actress.
  Fact 1.7: Arisan! followed 'Ibunda', which won all six major awards in 1986.
  Fact 1.8: Arisan! was the first Indonesian film to include two men kissing.
  Fact 1.9: The two men kissing in Arisan! are the characters Sakti and Nino, played by Tora Sudiro and Surya Saputra.
  Fact 1.10: Sakti and Nino won Best Actor and Best Supporting Actor at the Festival Film Indonesia (FFI).
Sentence 2: Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto: Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:`` Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October 1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 / sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
  Fact 2.0: Democratic Republic of Timor-Leste is the country's formal name in Tetum and Portuguese.
  Fact 2.1: The motto of Timor-Leste is 'Unidade, Acção, Progresso' in Portuguese, meaning 'Unity, Action, Progress'.
  Fact 2.2: The anthem of Timor-Leste is 'Patria', meaning 'Fatherland'.
  Fact 2.3: The capital and largest city of Timor-Leste is Dili.
  Fact 2.4: Dili is located at approximately 8 degrees 20 minutes S, 125 degrees 20 minutes E.
  Fact 2.5: The official languages of Timor-Leste are Tetum and Portuguese.
  Fact 2.6: Timor-Leste recognises 15 national languages.
  Fact 2.7: 96.9% of the population of Timor-Leste is Roman Catholic (2010).
  Fact 2.8: 3.1% of the population of Timor-Leste follows other religions (2010).
  Fact 2.9: The demonym of Timor-Leste is East Timorese, and Timorese and Maubere are informal demonyms.
  Fact 2.10: Timor-Leste is a unitary semi-presidential constitutional republic.
  Fact 2.11: Francisco Guterres is the President of Timor-Leste.
  Fact 2.12: Mari Alkatiri is the Prime Minister of Timor-Leste.
  Fact 2.13: The legislature of Timor-Leste is the National Parliament.
  Fact 2.14: Timor-Leste was formed from Portuguese Timor in the 16th century.
  Fact 2.15: Timor-Leste declared independence on 28 November 1975.
  Fact 2.16: Indonesia annexed Timor-Leste on 17 July 1976.
  Fact 2.17: UNTAET administered Timor-Leste from 25 October 1999.
  Fact 2.18: Timor-Leste restored independence on 20 May 2002.
  Fact 2.19: Timor-Leste has a total area of 15,410 km2 (5,950 sq mi), ranking 154th.
  Fact 2.20: Timor-Leste has a negligible water area.
  Fact 2.21: The 2015 census population of Timor-Leste was 1,167,242.
  Fact 2.22: The population density of Timor-Leste is 78 per km2 (202.0 per sq mi).
  Fact 2.23: The 2017 estimated GDP (PPP) of Timor-Leste was $4.567 billion.
  Fact 2.24: The 2017 estimated per capita GDP (PPP) of Timor-Leste was $5,479, ranking 148th.
  Fact 2.25: The 2014 estimated nominal GDP of Timor-Leste was $2.498 billion.
  Fact 2.26: The 2014 estimated nominal per capita GDP of Timor-Leste was $3,330.
  Fact 2.27: The HDI of Timor-Leste in 2015 was 0.605, medium, ranking 133rd.
  Fact 2.28: The currency of Timor-Leste is the United States Dollar (USD).
  Fact 2.29: Timor-Leste is in the UTC+9 time zone and drives on the left.
  Fact 2.30: The calling code of Timor-Leste is +670.
  Fact 2.31: The ISO 3166 code of Timor-Leste is TL.
  Fact 2.32: The internet TLD of Timor-Leste is .tl.
  Fact 2.33: The website of Timor-Leste is timor-leste.gov.tl.
  Fact 2.34: Fifteen further national languages are recognised by the Constitution of Timor-Leste.
  Fact 2.35: Centavo coins are also used in Timor-Leste.
  Fact 2.36: The tp internet domain has been phased out.

Retrieved items:
<item 1>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 1>

<item 2>
Iran
The President is responsible for the implementation of the Constitution and for the exercise of executive powers, except for matters directly related to the
Supreme Leader, who has the final say in all matters. The President appoints and supervises the Council of Ministers, coordinates government decisions, and
selects government policies to be placed before the legislature. Eight Vice-Presidents serve under the President, as well as a cabinet of twenty-two ministers,
who must all be approved by the legislature.
</item 2>

<item 3>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 3>

<item 4>
President of Sierra Leone
As the head of the executive branch of the Sierra Leone government, the president implements laws passed by parliament. The president has influence, especially
over members of the party of the President in the legislative branch of Parliament. The president constitutionally appoints judges of the Sierra Leone Judicial
branch, including judges of the high court, the court of appeals and the Supreme Court. The president heads a Cabinet of ministers, which must be approved by
the Parliament. The president is the most famous, the most powerful, and the most influential person in the Government of Sierra Leone. The President of Sierra
Leone is addressed as His Excellency. The current President of Sierra Leone is Rt. Brigadier Julius Maada Bio.
</item 4>

<item 5>
Azerbaijan People's Government
The Firqah-i Dimukrat, or Azerbaijani Democratic Party (ADP), publicly announced its formation in Tabriz on September 3, 1945 by a group of veteran communists
headed by Ja'far Pishevari. After the announcement, the communist, Soviet-supported Tudeh party dissolved its Azerbaijan chapter and ordered its members to join
ADP. ADP expanded throughout Iranian Azerbaijan, and initiated a local coup d'état with help from Soviet army, who prevented the Iranian army from intervening.
During the first week of September 1945, the Azerbaijani Democratic Party, led by Ja'far Pishevari, a long-time leader of the revolutionary movement in Gilan,
declared itself to be in control of Iranian Azerbaijan, promised liberal democratic reforms, and disbanded the local branch of Tudeh. Later in September 1945,
at its first congress, the Azerbaijani Democratic Party authorized the formation of a peasant's militia.
</item 5>

<item 6>
Mahmoud Ahmadinejad
Mahmoud Ahmadinejad ( ), born Mahmoud Sabbaghian (, 28 October 1956), is an Iranian politician who served as the sixth President of Iran from 2005 to 2013. He
was also the main political leader of the Alliance of Builders of Islamic Iran, a coalition of conservative political groups in the country.
</item 6>

<item 7>
Estanislau da Silva
After Timor Leste achieved independence in 2002, Da Silva was appointed as the country's first Minister for Agriculture, Forestry and Fisheries. On 10 July
2006, he was sworn in as the First Deputy Prime Minister of Timor Leste. He was sworn in as the acting Prime Minister on 19 May 2007 to replace José Ramos-Horta
who had been elected President of the young nation. He left office when Xanana Gusmão was sworn in as Prime Minister on 8 August 2007, following the June 2007
parliamentary election.
</item 7>

<item 8>
Azerbaijan People's Government
This militia started a bloodless coup on November 18, 1945 and by November 21, 1945 they had captured all remaining government posts in the province, and
Iranian Azerbaijan "became an autonomous republic under the direction of a 39-member national executive committee".  The reality of the power seems to have been
exercised by Mohammed Biriya, the Minister of Propaganda and head of the local secret police.At the same time, the US was steadily increasing its military
assistance to the Iranian government. Under pressure by the Western powers, the Soviet Union revoked its support of the newly created state and the Iranian
military succeeded in re-establishing Iranian rule in November 1946. According to Tadeusz Swietochowski:
</item 8>

<item 9>
Alexander Aris
Alexander Aris Myint San Aung (, ; born 12 April 1973) is an English civil rights activist. Alexander Aris is the elder son of Aung San Suu Kyi and Michael
Aris. He is also a grandson of Aung San, who achieved the Independence Of Myanmar (although he was assassinated in 1947, one year before the Independence)
</item 9>

<item 10>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 10>
=== END ITEM id=54bb8e183e1f301f ===

=== ITEM id=bc0a9cd54710de1d ===
Gold sentences and facts:
Sentence 0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 0.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 0.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 0.2: Myanmar lies along the Indian and Eurasian Plates, to the southeast of the Himalayas.
  Fact 0.3: To Myanmar's west is the Bay of Bengal.
  Fact 0.4: To Myanmar's south is the Andaman Sea.
  Fact 0.5: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 1: Of the 47 AFC member associations, a total of 44 teams entered the competition. The final tournament hosts Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
  Fact 1.0: Of the 47 AFC member associations, a total of 44 teams entered the competition.
  Fact 1.1: The final tournament hosts Thailand decided to participate in qualification.
  Fact 1.2: Thailand decided to participate in qualification despite having automatically qualified for the final tournament.
Sentence 2: The most common way for travellers to enter the country seems to be by air. According to the website Lonely Planet, getting into Myanmar is problematic: "No bus or train service connects Myanmar with another country, nor can you travel by car or motorcycle across the border – you must walk across.", and states that, "It is not possible for foreigners to go to/from Myanmar by sea or river." There are a small number of border crossings that allow the passage of private vehicles, such as the border between Ruili (China) to Mu-se, the border between Htee Kee (Myanmar) and Ban Phu Nam Ron (Thailand) (the most direct border between Dawei and Kanchanaburi), and the border between Myawaddy (Myanmar) and Mae Sot (Thailand). At least one tourist company has successfully run commercial overland routes through these borders since 2013. "From Mae Sai (Thailand) you can cross to Tachileik, but can only go as far as Kengtung. Those in Thailand on a visa run can cross to Kawthaung but cannot venture farther into Myanmar."
  Fact 2.0: The most common way for travellers to enter Myanmar seems to be by air.
  Fact 2.1: According to the website Lonely Planet, getting into Myanmar is problematic.
  Fact 2.2: Lonely Planet states: "No bus or train service connects Myanmar with another country, nor can you travel by car or motorcycle across the border – you must walk across."
  Fact 2.3: Lonely Planet states: "It is not possible for foreigners to go to/from Myanmar by sea or river."
  Fact 2.4: There are a small number of border crossings that allow the passage of private vehicles, such as the border between Ruili (China) and Mu-se.
  Fact 2.5: There is a border between Htee Kee (Myanmar) and Ban Phu Nam Ron (Thailand), the most direct border between Dawei and Kanchanaburi, that allows the passage of private vehicles.
  Fact 2.6: There is a border between Myawaddy (Myanmar) and Mae Sot (Thailand) that allows the passage of private vehicles.
  Fact 2.7: At least one tourist company has successfully run commercial overland routes through these borders since 2013.
  Fact 2.8: Lonely Planet states: "From Mae Sai (Thailand) you can cross to Tachileik, but can only go as far as Kengtung."
  Fact 2.9: Lonely Planet states: "Those in Thailand on a visa run can cross to Kawthaung but cannot venture farther into Myanmar."
Sentence 3: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos. Many Laotians believe it is inhabited by a seven-headed nāga who tried to protect them from an invasion by the Siamese army in 1827.
  Fact 3.0: That Dam (Lao ທາດດຳ, meaning Black Stupa) is a large stupa located in Vientiane, Laos.
  Fact 3.1: Many Laotians believe That Dam is inhabited by a seven-headed nāga.
  Fact 3.2: The seven-headed nāga tried to protect Laotians from an invasion by the Siamese army in 1827.

Retrieved items:
<item 1>
2017 FIFA Confederations Cup
Russia was announced as the hosts on 2 December 2010 after the country was awarded the hosting rights of the 2018 FIFA World Cup. The matches were played in
four different stadiums across four cities: Saint Petersburg, Moscow, Kazan, and Sochi. It was the first time Russia has hosted the tournament, and the third
time the Confederations Cup has been held in the European continent. As hosts, Russia qualified automatically for the tournament; they were joined by the six
winners of the FIFA confederation championships and the 2014 FIFA World Cup champions, Germany.
</item 1>

<item 2>
Switzerland
Swiss are fans of football and the national team is nicknamed the 'Nati'. The headquarters of the sport's governing body, the International Federation of
Association Football (FIFA), is located in Zürich. Switzerland hosted the 1954 FIFA World Cup, and was the joint host, with Austria, of the Euro 2008
tournament. The Swiss Super League is the nation's professional club league. For the Brasil 2014 World Cup finals tournament, the country's German-speaking
cantons will be closely monitored by local police forces to prevent celebrations beyond one hour after matches end. Europe's highest football pitch, at 2,000
metres (6,600 ft) above sea level, is located in Switzerland and is named the Ottmar Hitzfeld Stadium.
</item 2>

<item 3>
2018 FIFA World Cup
2018 FIFA World Cup Чемпионат мира по футболу FIFA 2018 Chempionat mira po futbolu FIFA 2018 2018 FIFA World Cup official logo Tournament details Host country
Russia Dates 14 June -- 15 July Teams 32 (from 5 confederations) Venue (s) 12 (in 11 host cities) Final positions Champions France (2nd title) Runners - up
Croatia Third place Belgium Fourth place England Tournament statistics Matches played 64 Goals scored 169 (2.64 per match) Attendance 3,031,768 (47,371 per
match) Top scorer (s) Harry Kane (6 goals) Best player (s) Luka Modrić Best young player Kylian Mbappé Best goalkeeper Thibaut Courtois Fair play award Spain ←
2014 2022 →
</item 3>

<item 4>
2018 FIFA World Cup
The 2018 FIFA World Cup will be the 21st FIFA World Cup, a quadrennial international football tournament contested by the men's national teams of the member
associations of FIFA. It is scheduled to take place in Russia from 14 June to 15 July 2018, after the country was awarded the hosting rights on 2 December 2010.
This will be the first World Cup held in Europe since the 2006 tournament in Germany; all but one of the stadium venues are in European Russia, west of the Ural
Mountains, to keep travel time manageable.
</item 4>

<item 5>
2026 FIFA World Cup
''Therefore, the 2026 World Cup could be hosted by one of the remaining four confederations: CONCACAF (North America; last hosted in 1994), CAF (Africa; last
hosted in 2010), CONMEBOL (South America; last hosted in 2014), or OFC (Oceania, never hosted before), or potentially by UEFA in case no bid from those four met
the requirements.
</item 5>

<item 6>
2015 Copa América
Originally, it was to be hosted by Brazil, as suggested by the Brazilian Football Confederation (CBF) in February 2011 due to CONMEBOL's rotation policy of
tournaments being held in alphabetical order. However, due to the organization of the 2013 FIFA Confederations Cup, 2014 FIFA World Cup and the 2016 Summer
Olympics in that country, Brazil decided against also hosting the Copa América. CONMEBOL’s president Nicolas Leoz had mentioned the possibility of the
tournament being organized in Mexico (despite this country not being a member of CONMEBOL) as part of the federation's centenary celebrations. Brazil and
Chile's Football Federations discussed the idea of swapping around the order of being hosts of the 2015 and 2019 tournaments. The swap was made official in May
2012.
</item 6>

<item 7>
2017 FIFA Confederations Cup
Russia was announced as the host on 2 December 2010 after the country was awarded the hosting rights of the 2018 FIFA World Cup. The matches were played in four
different stadiums across four cities: Saint Petersburg, Moscow, Kazan, and Sochi. It was the first time Russia has hosted the tournament, and the third time
the Confederations Cup has been held in the European continent. As hosts, Russia qualified automatically for the tournament; they were joined by the six winners
of the FIFA confederation championships and the 2014 FIFA World Cup champions, Germany.
</item 7>

<item 8>
Cricket World Cup
Sri Lanka as a co-host of the 1996 Cricket World Cup was the first host to win the tournament though the final was held in Pakistan. India won in 2011 as host
and was the first team to win in a final played in their own country. Australia repeated the feat in 2015. England is the only other host to have made the
final, in 1979. Other countries which have achieved or equalled their best World Cup results while co-hosting the tournament are New Zealand as finalists in
2015; Zimbabwe who reached the Super Six in 2003; and Kenya as semi-finalists in 2003. In 1987, co-hosts India and Pakistan both reached the semi-finals, but
were eliminated by Australia and England respectively. Australia in 1992, England in 1999, South Africa in 2003, and Bangladesh in 2011 have been the host teams
that were eliminated in the first round.
</item 8>

<item 9>
2026 FIFA World Cup
The FIFA Council went back and forth between 2013 and 2017 on limitations within hosting rotation based on the continental confederations. Originally, it was
set that bids to be host would not be allowed from countries belonging to confederations that hosted the two preceding tournaments. It was temporarily changed
to only prohibit countries belonging to the confederation that hosted the previous World Cup from bidding to host the following tournament, before the rule was
changed back to its prior state of two World Cups. However, the FIFA Council did make an exception to potentially grant eligibility to member associations of
the confederation of the second - to - last host of the FIFA World Cup in the event that none of the received bids fulfill the strict technical and financial
requirements. In March 2017, FIFA president Gianni Infantino confirmed that ``Europe (UEFA) and Asia (AFC) are excluded from the bidding following the selection
of Russia and Qatar in 2018 and 2022 respectively.
</item 9>

<item 10>
FIFA World Cup
The current format of the competition involves a qualification phase, which currently takes place over the preceding three years, to determine which teams
qualify for the tournament phase, which is often called the World Cup Finals. After this, 32 teams, including the automatically qualifying host nation (s),
compete in the tournament phase for the title at venues within the host nation (s) over a period of about a month.
</item 10>
=== END ITEM id=bc0a9cd54710de1d ===

=== ITEM id=c26caa1230e5a3ca ===
Gold sentences and facts:
Sentence 0: São José dos Campos (, meaning Saint Joseph of the Fields) is a major city and the seat of the municipality of the same name in the state of São Paulo, Brazil. One of the leading industrial and research centers with emphasis in aerospace sciences in Latin America, the city is located in the Paraíba Valley, between the two most active production and consumption regions in the country, São Paulo ( from the city) and Rio de Janeiro (). It is the main city of the Metropolitan Region of Vale do Paraíba e Litoral Norte. A native of São José dos Campos is called a "joseense" ().
  Fact 0.0: São José dos Campos means Saint Joseph of the Fields.
  Fact 0.1: São José dos Campos is a major city.
  Fact 0.2: São José dos Campos is the seat of the municipality of the same name in the state of São Paulo, Brazil.
  Fact 0.3: São José dos Campos is one of the leading industrial and research centers, with emphasis in aerospace sciences, in Latin America.
  Fact 0.4: São José dos Campos is located in the Paraíba Valley.
  Fact 0.5: São José dos Campos is located between the two most active production and consumption regions in the country, São Paulo and Rio de Janeiro.
  Fact 0.6: São José dos Campos is the main city of the Metropolitan Region of Vale do Paraíba e Litoral Norte.
  Fact 0.7: A native of São José dos Campos is called a "joseense".
Sentence 1: The Sisters of Saint Joseph of Nazareth, also called simply the Sisters of St Joseph or Josephites ("Black Josephites"), are a religious congregation who have their main centre in Whanganui, New Zealand. The congregation was a member of the Federation of the Sisters of St. Joseph which disbanded in 2013. The Sisters of St Joseph Whanganui received the Decree of Fusion with the Sisters of St Joseph of the Sacred Heart on 22 February 2013.
  Fact 1.0: The Sisters of Saint Joseph of Nazareth, also called the Sisters of St Joseph or Josephites ("Black Josephites"), are a religious congregation.
  Fact 1.1: The Sisters of Saint Joseph of Nazareth have their main centre in Whanganui, New Zealand.
  Fact 1.2: The Sisters of Saint Joseph of Nazareth were a member of the Federation of the Sisters of St. Joseph.
  Fact 1.3: The Federation of the Sisters of St. Joseph disbanded in 2013.
  Fact 1.4: The Sisters of St Joseph Whanganui received the Decree of Fusion with the Sisters of St Joseph of the Sacred Heart on 22 February 2013.

Retrieved items:
<item 1>
José Antunes Sobrinho
The city has a unique status in Brazil, as it is an administrative division rather than a legal municipality like other cities in Brazil. The name 'Brasília' is
commonly used as a synonym for the Federal District through synecdoche; However, the Federal District is composed of 31 administrative regions, only one of
which is Brasília proper, with a population of 209,926 in a 2011 survey; Demographic publications generally do not make this distinction and list the population
of Brasília as synonymous with the population of the Federal District, considering the whole of it as its metropolitan area. The city was one of the main host
cities of the 2014 FIFA World Cup. Additionally, Brasília hosted the 2013 FIFA Confederations Cup.
</item 1>

<item 2>
Juca de Oliveira
Juca de Oliveira (born José de Oliveira Santos; March 16, 1935 in Itapira, São Paulo, Brazil) is a Brazilian actor.
</item 2>

<item 3>
São José dos Quatro Marcos
São José dos Quatro Marcos is a municipality in the state of Mato Grosso in the Central-West Region of Brazil.
</item 3>

<item 4>
Campestre do Menino Deus
Campestre do Menino Deus ("Campestral of Child God") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in north Santa Maria.
</item 4>

<item 5>
José Antunes Sobrinho
Brasília has also been the focus of modern-day literature. Published in 2008, The World In Grey: Dom Bosco's Prophecy, by author Ryan J. Lucero, tells an
apocalypticle story based on the famous prophecy from the late 19th century by the Italian saint Don Bosco. According to Don Bosco's prophecy: "Between
parallels 15 and 20, around a lake which shall be formed; A great civilization will thrive, and that will be the Promised Land." Brasília lies between the
parallels 15° S and 20° S, where an artificial lake (Paranoá Lake) was formed. Don Bosco is Brasília's patron saint.
</item 5>

<item 6>
Santiago de Cassurrães e Póvoa de Cervães
Santiago de Cassurrães e Póvoa de Cervães is a civil parish in the municipality of Mangualde, Portugal. It was formed in 2013 by the merger of the former
parishes Santiago de Cassurrães and Póvoa de Cervães. The population in 2011 was 1,414, in an area of 30.03 km².
</item 6>

<item 7>
São José dos Campos
São José dos Campos (, meaning Saint Joseph of the Fields) is a major city and the seat of the municipality of the same name in the state of São Paulo, Brazil.
One of the leading industrial and research centers with emphasis in aerospace sciences in Latin America, the city is located in the Paraíba Valley, between the
two most active production and consumption regions in the country, São Paulo ( from the city) and Rio de Janeiro (). It is the main city of the Metropolitan
Region of Vale do Paraíba e Litoral Norte. A native of São José dos Campos is called a "joseense" ().
</item 7>

<item 8>
São José do Mantimento
São José do Mantimento is a Brazilian municipality located in the state of Minas Gerais. The city belongs to the mesoregion of Zona da Mata and to the
microregion of Manhuaçu.
</item 8>

<item 9>
Frank Campos
Born in Havana, Campos played in organized baseball for nine seasons (1944–1945; 1948–1954). He made his debut with Washington after winning the 1951 batting
championship of the Class B Tri-State League, batting .368 with 177 hits. In his debut game for the Senators on September 11, 1951, Campos doubled in his first
MLB at bat off Howie Judson of the Chicago White Sox. He continued his hot streak by racking up four multi-hit games in his next seven Major League appearances,
and batted .423 with 11 hits in 26 at bats during his September trial.
</item 9>

<item 10>
Pedro Álvares Cabral
Pedro Álvares Cabral (European Portuguese: (ˈpeðɾu ˈaɫvɐr (ɨ) ʃ kɐˈβɾaɫ) or Brazilian Portuguese: (ˈpedɾu ˈawvaɾis kaˈbɾaw); c. 1467 or 1468 -- c. 1520) was a
Portuguese nobleman, military commander, navigator and explorer regarded as the European discoverer of Brazil. In 1500 Cabral conducted the first substantial
exploration of the northeast coast of South America and claimed it for Portugal. While details of Cabral's early life remain unclear, it is known that he came
from a minor noble family and received a good education. He was appointed to head an expedition to India in 1500, following Vasco da Gama's newly - opened route
around Africa. The undertaking had the aim of returning with valuable spices and of establishing trade relations in India -- bypassing the monopoly on the spice
trade then in the hands of Arab, Turkish and Italian merchants.
</item 10>
=== END ITEM id=c26caa1230e5a3ca ===

=== ITEM id=b7f37462f9707b4b ===
Gold sentences and facts:
Sentence 0: The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands and the Paracel Islands.
  Fact 0.0: The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum.
  Fact 0.1: The Zone 5 Military Museum is located at 3 Duy Tân, Da Nang, Vietnam.
  Fact 0.2: The museum covers all Vietnamese resistance to foreign occupation from the Chinese occupation.
  Fact 0.3: The museum covers Vietnamese resistance in the First Indochina War with the French.
  Fact 0.4: The museum covers Vietnamese resistance in the Vietnam War.
  Fact 0.5: The museum covers the current standoff with China over the Spratly Islands and the Paracel Islands.
Sentence 1: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa District), and Spratly Islands (Trường Sa District), are also part of this region.
  Fact 1.0: South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam.
  Fact 1.1: South Central Coast consists of the independent municipality of Đà Nẵng and seven other provinces.
  Fact 1.2: The two southern provinces, Ninh Thuận and Bình Thuận, are sometimes seen as part of the Southeast region.
  Fact 1.3: The Paracel Islands (Hoàng Sa District) are part of South Central Coast.
  Fact 1.4: The Spratly Islands (Trường Sa District) are part of South Central Coast.
Sentence 2: A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for courier flights.
  Fact 2.0: A Lưới is a rural district of Thừa Thiên-Huế Province.
  Fact 2.1: A Lưới is in the North Central Coast region of Vietnam.
  Fact 2.2: A Lưới is located west in the highly mountainous area of A Shau Valley.
  Fact 2.3: A Lưới borders Laos.
  Fact 2.4: The population of A Lưới includes many Bru, Hoa and Tà Ôi people.
  Fact 2.5: As of 2003, the A Lưới district had a population of 38,616.
  Fact 2.6: The A Lưới district covers an area of 1,229 km².
  Fact 2.7: The capital of the A Lưới district is at A Lưới.
  Fact 2.8: The capital A Lưới is a former French airfield.
  Fact 2.9: The A Lưới airfield was later used by the Americans in Operation Delaware.
  Fact 2.10: The A Lưới airfield was later used by the North Vietnamese for courier flights.

Retrieved items:
<item 1>
A Don
A Don is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 1>

<item 2>
A Lim
A Lim is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 2>

<item 3>
A Lưới District
A Lưới is a rural district of Thừa Thiên-Huế Province in the North Central Coast region of Vietnam. It is located west in the highly mountainous area of A Shau
Valley bordering Laos. The population includes many Bru, Hoa and Tà Ôi people. As of 2003 the district had a population of 38,616. The district covers an area
of 1,229 km² and its capital lies at A Lưới, a former French airfield, later used by the Americans in Operation Delaware and then by the North Vietnamese for
courier flights.
</item 3>

<item 4>
Zone 5 Military Museum, Danang
The Zone 5 Military Museum (Bao Tang Khu 5) is a military museum located at 3 Duy Tân, Da Nang, Vietnam. It covers all Vietnamese resistance to foreign
occupation from the Chinese occupation, the First Indochina War with the French, the Vietnam War and the current standoff with China over the Spratly Islands
and the Paracel Islands.
</item 4>

<item 5>
Lung Leng
Lung Leng is an archaeological site located in Sa Binh commune, Sa Thầy District, Kon Tum Province of the Central Highlands region of Vietnam.
</item 5>

<item 6>
A Doi
A Doi is a village in south-eastern Laos near the border with Vietnam. It is located in Kaleum District in Sekong Province.
</item 6>

<item 7>
Viengthong District, Houaphanh
Viengthong is a district ("muang") of Houaphanh Province in northeastern Laos. It is the gateway to the Nam Et-Phou Louey National Protected Area (NPA), which
is home to a number of endangered species including tigers. The park headquarters are in the town.
</item 7>

<item 8>
Freeflight International Airport
Freeflight International Airport, also known as Dyess Army Airfield, is a military airbase at Roi-Namur on Kwajalein Atoll, Marshall Islands. It is owned by the
United States Army. This airport is assigned the location identifier ROI by the FAA, but has received no designation by the IATA.
</item 8>

<item 9>
Lumapas, Brunei-Muara
Lumapas is a mukim in the Brunei-Muara district of Brunei. It is located in the south of the Brunei-Muara district, bordering the water village mukims and Mukim
Kianggeh to the north, Mukim Kota Batu and Pulau Berambang (Kota Batu) to the north and east, Limbang, Sarawak (Malaysia) to the east and south, Mukim Pengkalan
Batu to the west and Mukim Kilanas to the west and north.
</item 9>

<item 10>
Air Force Armament Museum
The Air Force Armament Museum, adjacent to Eglin Air Force Base, Florida, is the only facility in the U.S. dedicated to the display of Air Force armament.
Founded in 1975, it was originally located in a converted gymnasium on the northeastern edge of the Eglin main base, adjacent to Valparaiso, Florida.
</item 10>
=== END ITEM id=b7f37462f9707b4b ===
