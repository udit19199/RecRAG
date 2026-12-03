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

=== ITEM id=f53671593c8c4516 ===
Gold sentences and facts:
Sentence 0: The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the largest completely within the state.
  Fact 0.0: The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland.
  Fact 0.1: There are three main river drainages for central Maryland.
  Fact 0.2: The Potomac River lies to the west of central Maryland and passes through Washington, D.C.
  Fact 0.3: The Patapsco River lies to the northeast of central Maryland and passes through Baltimore.
  Fact 0.4: The Patuxent River lies between the Potomac River and the Patapsco River.
  Fact 0.5: The Patuxent watershed had a rapidly growing population of 590,769 in 2000.
  Fact 0.6: The Patuxent River is the largest river entirely within Maryland.
  Fact 0.7: The Patuxent River is the longest river entirely within Maryland.
  Fact 0.8: The Patuxent watershed is the largest watershed completely within Maryland.
Sentence 1: A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years (average 9.85). A US breed club survey puts the average lifespan at 9.4 years. 1 in 4 lived to 13 years or more while 1 in 5 do n't live past 5 years.
  Fact 1.0: A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years.
  Fact 1.1: A UK Kennel Club survey puts the average lifespan of the breed at 9.85 years.
  Fact 1.2: A US breed club survey puts the average lifespan of the breed at 9.4 years.
  Fact 1.3: 1 in 4 of the breed lived to 13 years or more.
  Fact 1.4: 1 in 5 of the breed do not live past 5 years.

Retrieved items:
<item 1>
Orange River
Orange Gariep, Oranje, Senqu River Sunset over the Orange River near Upington in the Northern Cape Countries Lesotho, South Africa, Namibia Tributaries - right
Caledon River, Vaal River, Fish River (Namibia) Landmarks Gariep Dam, Augrabies Falls Source Thaba Putsoa - location Maloti Mountains (Drakensberg), Lesotho -
elevation 3,350 m (10,991 ft) Mouth Alexander Bay - location Atlantic Ocean Length 2,200 km (1,367 mi) Basin 973,000 km (375,677 sq mi) Discharge - average 365
m / s (12,890 cu ft / s) The course and watershed of the Orange River, Caledon River and Vaal River. This map shows a conservative border for the watershed.
Specifically, the Kalahari basin is excluded, as some sources say it is endorheic. Some other sources using computational methods show a basin which includes
parts of Botswana (and hence of the Kalahari).
</item 1>

<item 2>
Alluvial (horse)
Alluvial was sired by U.S. Racing Hall of Fame inductee Buckpasser, who in turn was sired by the 1953 United States Horse of the Year, Tom Fool, out of the Hill
Prince mare Bayou. Alluvial was a half-sister, through Bayou, to the graded stakes race winning filly Batteur, who won the Santa Monica Handicap, Santa
Margarita Handicap, Santa Maria Handicap, and Santa Barbara Handicap, as well as the New York Handicap.
</item 2>

<item 3>
List of retired Atlantic hurricane names
In 1955, it was decided to start retiring the names of significant tropical cyclones for 10 years after which they might be reintroduced, with the names Carol
and Edna reintroduced ahead of the 1965 and 1968 hurricane seasons respectively. At the 1969 Interdepartmental hurricane conference the naming lists were
revised after it was decided that the names Carol, Edna and Hazel, would be permanently retired because of their importance to the research community. It was
also decided that any significant hurricane in the future would also be permanently retired. Ahead of the 1971 Atlantic hurricane season, 10 lists of hurricane
names were inaugurated, by the National Oceanic and Atmospheric Administration. In 1977 it was decided that the World Meteorological Organization's Hurricane
Committee (WMO) would control the names used, who subsequently decided that six lists of names would be used in the Atlantic Ocean from 1979 onwards with male
names included. Since 1979 the same six lists have been used by the United States National Hurricane Center (NHC) to name systems, with names of significant
tropical cyclones retired from the lists permanently and replaced with new names as required at the following year's hurricane committee meeting.
</item 3>

<item 4>
Mary Anning
After her death in 1847, her unusual life story attracted increasing interest. An uncredited author in All the Year Round, edited by Charles Dickens, wrote of
her in 1865 that ``(t) he carpenter's daughter has won a name for herself, and has deserved to win it. ''It has often been claimed that her story was the
inspiration for the 1908 tongue - twister`` She sells seashells on the seashore'' by Terry Sullivan. In 2010, one hundred and sixty - three years after her
death, the Royal Society included Anning in a list of the ten British women who have most influenced the history of science.
</item 4>

<item 5>
Beaurivage River
The Beaurivage River is a river in Quebec that flows from Thetford Mines and empties in the Chaudière River, near Saint-Romuald, Quebec. It is a body of water
mostly known for its annual canoe race beginning at Saint-Patrice-de-Beaurivage, Quebec and finishing at Saint-Gilles, Quebec.
</item 5>

<item 6>
Golden Retriever
The Golden Retriever was originally bred in Scotland in the mid-19th century. At that time, wildfowl hunting was a popular sport for the wealthy Scottish elite,
but the existing retriever breeds were inadequate for retrieving downed game from both water and land. Retrieving from both land and water was necessary because
the hunting grounds of the time were pocketed with marshy ponds and rivers. Consequently, the best water spaniels were crossed with the existing retrievers,
resulting in the establishment of the breed today known as the Golden Retriever. The Golden Retriever was first developed near Glen Affric in Scotland, at
``Guisachan '', the highland estate of Dudley Marjoribanks, 1st Baron Tweedmouth. For many years, what breeds were originally crossed was disputed, but in 1952,
the publication of Marjoribanks' breeding records from 1835 to 1890 dispelled the myth concerning the purchase of a whole troupe of Russian tracker sheepdogs
from a visiting circus; instead it details a careful line - breeding program. Commonly, the breed is said to have originated from the Russian tracker.
</item 6>

<item 7>
Paterson River
Paterson River, a perennial river that is part of the Hunter River catchment, is located in the Hunter and Mid North Coast regions of New South Wales,
Australia.
</item 7>

<item 8>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 8>

<item 9>
Crooked Run (Catawissa Creek tributary)
Crooked Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North Union
Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. However,
it is impaired by atmospheric deposition. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pocono Formation and the main
soils are the Leck Kill soil and the Hazleton soil.
</item 9>

<item 10>
Klehini River
The Klehini River is about long from its source in British Columbia to its mouth at the Chilkat River, of which it is the largest tributary. The Klehini River
is renowned for its salmon runs, its biannual congregation of bald eagles—the second largest in the Haines area after the Chilkat River's Council Grounds—and
for the Klehini Falls. The Klehini also delineates the northern boundary of the Chilkat Range.
</item 10>

<item 11>
VX-6
Air Development Squadron Six (VX-6 or AIRDEVRON SIX, commonly referred to by its nickname, "puckered penguins") was a United States Navy Air Development
Squadron based at McMurdo Station, Antarctica. Established at Naval Air Station Patuxent River, Maryland on 17 January 1955, the squadron's mission was to
conduct operations in support of Operation Deep Freeze, the operational component of the United States Antarctic Program.
</item 11>

<item 12>
Elliott Bay
Elliott Bay is a part of the Central Basin region of Puget Sound in the U.S. state of Washington that extends southeastward between West Point in the north and
Alki Point in the south. Seattle was founded on this body of water in the 1850s and has since grown to encompass it completely. The waterway it provides to the
Pacific Ocean has served as a key element of the city's economy, enabling the Port of Seattle to become one of the busiest ports in the United States.
</item 12>

<item 13>
Seal River (Manitoba)
The Seal River is a river in the Northern Region of Manitoba, Canada. It travels from Shethanei Lake to the Hudson Bay. The river was nominated for the Canadian
Heritage Rivers System in 1987 and was officially listed in 1992.
</item 13>

<item 14>
Landover, Maryland
Landover is an unincorporated community and census-designated place in Prince George's County, Maryland, United States. Landover is located within very close
proximity to Washington D.C. although it does not directly border Washington D.C. unlike its neighboring communities, Chapel Oaks and Fairmount Heights, which
directly border Washington D.C. and go all the way up to/ touch the Maryland/ D.C. line. As of the 2010 census it had a population of 23,078.
</item 14>

<item 15>
USS Sea Devil (SSN-664)
USS "Sea Devil" (SSN-664), a "Sturgeon"-class attack submarine, was the second ship of the United States Navy to be named for the sea devil ("Manta birostria"),
also known as the manta ray or devil ray, the largest of all living rays, noted for power and endurance.
</item 15>

<item 16>
Elephant seal
Elephant seals spend up to 80% of their lives in the ocean. They can hold their breath for more than 100 minutes -- longer than any other noncetacean mammal.
Elephant seals dive to 1,550 m beneath the ocean's surface (the deepest recorded dive of an elephant seal is 2,388 m (7,835 ft) by a southern elephant seal).
The average depth of their dives is about 300 to 600 m (980 to 1,970 ft), typically for around 20 minutes for females and 60 minutes for males, as they search
for their favorite foods, which are skates, rays, squid, octopuses, eels, small sharks and large fish. Their stomachs also often contain gastroliths. They spend
only brief amounts of time at the surface to rest in between dives (2 - 3 minutes). Females tend to dive a bit deeper due to their prey source.
</item 16>

<item 17>
Police
With the initial investment of £4,200, the new trial force of the Thames River Police began with about 50 men charged with policing 33,000 workers in the river
trades, of whom Colquhoun claimed 11,000 were known criminals and "on the game." The force was a success after its first year, and his men had "established
their worth by saving £122,000 worth of cargo and by the rescuing of several lives." Word of this success spread quickly, and the government passed the Marine
Police Bill on 28 July 1800, transforming it from a private to public police agency; now the oldest police force in the world. Colquhoun published a book on the
experiment, The Commerce and Policing of the River Thames. It found receptive audiences far outside London, and inspired similar forces in other cities,
notably, New York City, Dublin, and Sydney.
</item 17>

<item 18>
Picard River
The Picard River is a river in Dominica. It rises on the northern slopes of Morne Diablotins, flowing northwest to reach the Caribbean Sea at Prince Rupert Bay
on the country's northwestern coast, close to the town of Portsmouth.
</item 18>

<item 19>
Lake Ainslie
Lake Ainslie on Cape Breton Island is the largest natural freshwater lake in Nova Scotia. The Southwest Margaree River starts at the lake and empties into the
Gulf of Saint Lawrence. The lake is approximately 20 km long and averages 5 km in width.
</item 19>

<item 20>
Alex Partridge
Alex Partridge (born 25 January 1981 in San Francisco) is a British rower, and an Olympic silver and bronze medallist.
</item 20>

<item 21>
Philadelphia
Historically, Philadelphia sourced its water by the Fairmount Water Works, the nation's first major urban water supply system. In 1909, Water Works was
decommissioned as the city transitioned to modern sand filtration methods. Today, the Philadelphia Water Department (PWD) provides drinking water, wastewater
collection, and stormwater services for Philadelphia, as well as surrounding counties. PWD draws about 57 percent of its drinking water from the Delaware River
and the balance from the Schuylkill River. The public wastewater system consists of three water pollution control plants, 21 pumping stations, and about 3,657
miles of sewers. A 2007 investigation by the Environmental Protection Agency found elevated levels of Iodine-131 in the city's potable water.[citation needed]
In 2012, the EPA's readings discovered that the city had the highest readings of I-131 in the nation. The city campaigned against an Associated Press report
that the high levels of I-131 were the results of local gas drilling in the Upper Delaware River.[citation needed]
</item 21>

<item 22>
Victor-class submarine
The Victor class, Soviet designations Project 671 "Yorsh, Project 671RT "Syomga and Project 671RTM/RTMK "Shchuka", (NATO reporting names Victor I, Victor II and
Victor III respectively), are series of nuclear-powered attack submarines built in the Soviet Union and operated by the Soviet Navy. Since 1960s, 48 units were
built in total of the last remaining units are currently in service with the Russian Navy. The Victor-class submarines featured a teardrop shape, which allowed
them to travel at high speed. These vessels were primarily designed to protect Soviet surface fleets and to attack American ballistic missile submarines.
Project 671 begun in 1959 and design task was assigned to SKB-143, one of the two predecessors (the other being OKB-16) of the famous Malachite Central Design
Bureau, which would eventually become one of the three Soviet/Russian submarine design centers, along with Rubin Design Bureau and Lazurit Central Design
Bureau.
</item 22>

<item 23>
Angwantibo
The males mate with all available females whose territory overlaps with theirs. Copulation takes place hanging onto a branch. Gestation lasts 130 days and
births are of a single offspring. The juvenile clasps itself first to the belly of the mother and later she may park her offspring on a branch while she goes
searching for food. Within three to four months the young are weaned, at about six months it leaves its mother, and at an age of eight to ten months it becomes
fully mature. The life expectancy of angwantibos is at most 13 years.
</item 23>

<item 24>
Little Muncy Creek
Little Muncy Creek is the major tributary of Muncy Creek in Lycoming and Sullivan Counties, Pennsylvania, United States. Via Muncy Creek and the West Branch
Susquehanna River, it is part of the Susquehanna River drainage basin and waters from it flow ultimately into the Chesapeake Bay.
</item 24>

<item 25>
West Branch Run
West Branch Run (also known as West Branch Little Fishing Creek ) is a tributary of Little Fishing Creek in Lycoming County and Columbia County, in
Pennsylvania, in the United States. It is approximately long and flows through Jordan Township, Lycoming County and . The area of the stream's watershed is .
The stream's only named tributary is Shingle Run. West Branch Run flows through a valley known as California Hollow, which is listed as a "locally significant
site" on the Columbia County Natural Areas Inventory. The Shoemaker Covered Bridge also crosses the stream, as does at least one other bridge in Lycoming
County.
</item 25>

<item 26>
Brunswick Boat Group
The Brunswick Boat Group, headquartered in Knoxville, Tennessee, United States, is the largest maker of pleasure boats in the world. The company's net sales
were US$1.7 billion in 2008, and US$1.0 billion in 2012. The Boat Group makes Sea Ray, Bayliner and Meridian pleasure boats; Boston Whaler offshore fishing
boats; and Crestliner, Cypress Cay, Harris (formerly FloteBote), Lowe, Lund, Princecraft fishing, deck and pontoon boats. Brunswick is one of the largest boat
makers by units in Europe, with Quicksilver, Uttern and Valiant boat brands. In New Zealand, Brunswick also owns the Rayglass boat brand. Brunswick markets its
specialty boats through Brunswick Commercial and Government Products. Attwood and Kellogg boat parts and accessories, once a part of the group, are now a part
of the Mercury Marine group.
</item 26>

<item 27>
Philby's partridge
Philby's partridge or Philby's rock partridge ("Alectoris philbyi"), is a relative of the chukar, red-legged partridge and barbary partridges and is native to
southwestern Saudi Arabia and northern Yemen. Although similar in appearance to other "Alectoris" species, Philby's partridge can be distinguished by its black
cheeks and throat. Although not currently listed as an endangered species, the Arab Spring and destruction of its fragile habitat in the tribal areas of
Northern Yemen had led to concerns about the survival of this species. The name commemorates the British explorer St John Philby.
</item 27>

<item 28>
Canadian Bird-class patrol vessel
The Bird-class patrol vessels were a class of patrol vessels operated by the Royal Canadian Navy (RCN) during the Cold War. The class derives its name from
large birds found in Canada and was designed by the RCN as a replacement for the remaining Second World War-era Fairmile motor launches used for coastal patrol.
</item 28>

<item 29>
USS Rhodes (DE-384)
USS "Rhodes" (DE-384) was an "Edsall"-class destroyer escort built for the United States Navy during World War II. She served in the Atlantic Ocean and the
Pacific Ocean and provided destroyer escort protection against submarine and air attack for Navy vessels and convoys. Post-war she served the Navy as a radar
picket ship.
</item 29>

<item 30>
Mud Run (Green Creek tributary)
Mud Run is a tributary of Green Creek in Columbia County, Pennsylvania, in the United States. It is long and flows through Greenwood Township. The stream's
watershed has an area of 13.3 square miles and is located in Greenwood Township, Orange Township, and Mount Pleasant Township. The stream is in the ridge and
valley physiographic province. Its annual load of sediment is . The Kramer Covered Bridge crosses the stream.
</item 30>

<item 31>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 31>

<item 32>
Montana
Montana contains thousands of named rivers and creeks, 450 miles (720 km) of which are known for "blue-ribbon" trout fishing. Montana's water resources provide
for recreation, hydropower, crop and forage irrigation, mining, and water for human consumption. Montana is one of few geographic areas in the world whose
rivers form parts of three major watersheds (i.e. where two continental divides intersect). Its rivers feed the Pacific Ocean, the Gulf of Mexico, and Hudson
Bay. The watersheds divide at Triple Divide Peak in Glacier National Park.
</item 32>

<item 33>
John W. Nyquist
John Walfrid Nyquist (born February 11, 1933) is a retired a vice admiral in the United States Navy. He was born in San Diego, California, the son of rear
admiral Nels Walfrid Nyquist and Irma Beske. He attended the University of Minnesota and United States Naval Academy, graduating from the latter in 1955. He is
a former commander of Destroyer Squadron 26, Destroyer Squadron 20, USS "Semmes" (DDG-18) and Cruiser-Destroyer Group Five. He also worked in the Office of the
Chief of Naval Operations as Assistant Deputy Chief of Naval Operations, Surface Warfare, and Assistant Chief of Naval Operations, Surface Warfare. He retired
in 1991. His awards include the Distinguished Service Medal, the Legion of Merit, the Bronze Star, the Meritorious Service Medal, the Navy Commendation Medal
two Meritorious Unit Commendations. In retirement he worked for Trex Enterprises Corporation, and is currently a defense consultant. He resides in Coronado,
California, with his wife Penelope Ann Lyon.
</item 33>

<item 34>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 34>

<item 35>
Eureka Marsh
Eureka Marsh ("previously known as Palco Marsh") is an area adjacent to Humboldt Bay on the coast of the Pacific Ocean in Humboldt County, California.
</item 35>

<item 36>
USS Severn (1867)
The first USS "Severn" was a wooden screw sloop of war in commission in the United States Navy from 1869 to 1871. She was named for Severn River in Maryland.
</item 36>

<item 37>
Saint-Maurice River
The Saint-Maurice River (Atikamekw: "Tapiskwan sipi") flows North to South in central Quebec from Gouin Reservoir to empty into the Saint Lawrence River at
Trois-Rivières, in the province of Quebec, in Canada. From its source at Gouin Reservoir, located at the same latitude as the Lac Saint-Jean, the river has a
total drop of about 405 meters, to finally reach the St. Lawrence river at Trois-Rivières. The river is 563 km in length and has a drainage basin of 43,300 km²
(16,700 sq.miles). Saint-Maurice river is one of the most important tributaries of the St. Lawrence river.
</item 37>

<item 38>
Parramatta River
The Parramatta River is an intermediate tide dominated, drowned valley estuary located in Sydney, New South Wales, Australia. With an average depth of , the
Parramatta River is the main tributary of Sydney Harbour, a branch of Port Jackson. Secondary tributaries include the smaller Lane Cove and Duck rivers.
</item 38>

<item 39>
Briar Creek (Susquehanna River tributary)
Briar Creek is a tributary of the Susquehanna River in Columbia County, Pennsylvania, in the United States. It is in length. The stream has a watershed area of
33.0 square miles. It flows through Briar Creek Township and the borough of Briar Creek. The area near the creek was originally inhabited by the Lenni Lenape
and the Shawanese. European settlers arrived in the 1770s.
</item 39>

<item 40>
A Dog's Purpose (film)
His strong spirit is reborn and reincarnated as a newborn Retriever puppy in 1961. Toby leaves his cage at a puppy mill and is found by two garbage men who plan
to sell him for their own profit. They leave to drink and Toby is spotted locked inside their pick - up truck by a young boy named Ethan and his mother, who
rescue him from the brink of death by heatstroke. After they convince Ethan's father, the dog is allowed to stay and renamed Bailey.
</item 40>

<item 41>
Southern Yacht Club
The Southern Yacht Club is located in New Orleans, Louisiana's West End neighborhood, on the shores of Lake Pontchartrain. Established on July 21, 1849, it is
the second oldest yacht club in the United States and a founding member of the Gulf Yachting Association.
</item 41>

<item 42>
Vern McGrew
McGrew undertook post-graduate study at the University of Texas and later the University of Texas Law School. He signed up for military service from 1954 to
1956. He did not take part in athletics in his later life and instead used his studies to gain a placement at Humble Oil, at which he spent 30 years of his
working life. He retired in the 1980s and lived until the age of 82. He died at Methodist Hospital in Houston.
</item 42>

<item 43>
Chesapeake Bay Retriever
A UK Kennel Club survey puts the median lifespan of the breed at 10.75 years (average 9.85). A US breed club survey puts the average lifespan at 9.4 years. 1 in
4 lived to 13 years or more while 1 in 5 do n't live past 5 years.
</item 43>

<item 44>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 44>

<item 45>
Iberian frog
The Iberian frog,Iberian stream frog or rana patilarga ("Rana iberica") is a species of frog in the family Ranidae found in Portugal and Spain. Its natural
habitats are rivers, mountain streams and swamps. It is threatened by habitat loss, introduced species, climate change, water contamination, and increased
ultraviolet radiation.
</item 45>

<item 46>
Beberibe River
Beberibe River is a river located in Pernambuco, Brazil. The river rises in the city of Camaragibe from the confluence of the rivers Araçá and Pacas, and is
23.7 km long. Its drainage basin measures 81 square kilometers and includes the following cities: Recife ( 65% ), Olinda ( 21% ) and Camaragibe ( 14% ). Today,
the main tributaries are the Euclides channel, Malaria channel and Vasco da Gama channel all located in Recife metropolitan area. The Beberibe meets the
Capibaribe River near to the end of Aurora street (Recife city center) to flow into the Atlantic Ocean. The name Beberibe means "where the sugar cane grows".
</item 46>

<item 47>
Portugal
There are more than 100 freshwater fish species, varying from the giant European catfish (in the Tagus International Natural Park) to some small and endemic
species that live only in small lakes (along the western portion of country, for example). Some of these rare and specific species are highly endangered because
of habitat loss, pollution and drought. Up-welling along the west coast of Portugal makes the sea extremely rich in nutrients and diverse species of marine
fish; the Portuguese marine waters are one of the richest in the world. Marine fish species are more common, and include thousands of species, such as the
sardine (Sardina pilchardus), tuna and Atlantic mackerel. Bioluminescent species are also well represented (including species in different colour spectrum and
forms), like the glowing plankton that are possible to observe in some beaches.
</item 47>

<item 48>
Pawnee River
The Pawnee River is a river in southwestern Kansas in the United States, about long. It is a tributary of the Arkansas River, which in turn is a branch of the
Mississippi River.
</item 48>

<item 49>
Denel 35mm Dual Purpose Gun
The Denel 35mm Dual Purpose Gun (35DPG) is a close-in weapon system (CIWS) for warships built in South Africa by Denel Land Systems. It is currently in service
on the Valour class frigates of the South African Navy.
</item 49>

<item 50>
Coles Creek (Pennsylvania)
Coles Creek (also known as Cole's Creek) is a tributary of Fishing Creek, in Columbia County, Pennsylvania and Sullivan County, Pennsylvania, in the United
States. It is long and is the first named tributary of Fishing Creek downstream of where East Branch Fishing Creek and West Branch Fishing Creek meet to form
Fishing Creek. The creek is on the edge of Columbia County and parts of its watershed are in Luzerne County.
</item 50>

<item 51>
Staaten River
The river rises of the western slopes of the Great Dividing Range approximately west of Cairns. The river flows generally northwest to the Staaten River
National Park and then west, joined by eleven minor tributaries before reaching its mouth and emptying into the Gulf of Carpentaria. From source to mouth the
river's waters overflow into intertwining lagoons that create an enormous wetland sanctuary for a vast array of unique wildlife and plants. When the rains of
the wet season cease, the Staaten River retreats from the floodplains and wetlands and becomes little more than a thread trickling down wide sand banks and a
string of important lagoon refuges. The river descends over its course.
</item 51>

<item 52>
Taggerty River
The Taggerty River, a minor inland perennial river of the Goulburn Broken catchment, part of the Murray-Darling basin, is located in the lower South Eastern
Highlands bioregion and Northern Country/North Central regions of the Australian state of Victoria. The headwaters of the Taggerty River rise on the
northwestern slopes of the Yarra Ranges, below Lake Mountain and descend to flow into the Steavenson River near .
</item 52>

<item 53>
A Distinguished Member of the Humane Society
A Distinguished Member of the Humane Society is an 1831 oil on canvas work by English painter Sir Edwin Henry Landseer depicting a Newfoundland dog. The
original was damaged in a flood whilst on loan to the Tate Gallery in 1928, and was returned to public view for the first time in 50 years after it was restored
in 2009.
</item 53>

<item 54>
2,000-yard club
MVP OPOY HOF Retired Ref 1973 O.J. Simpson Buffalo Bills 14 332 2,003 12 6.0 143.1 7 Yes Yes 1985 Yes 1984 Eric Dickerson Los Angeles Rams 16 379 2,105 14 5.6
131.6 14 No No 1999 Yes 1997 Barry Sanders Detroit Lions 16 335 2,053 11 6.1 128.3 Yes Yes Yes 1998 Terrell Davis Denver Broncos 16 392 2,008 21 5.1 125.5 Yes
Yes 2017 Yes 5 2003 Jamal Lewis Baltimore Ravens 16 387 2,066 14 5.3 129.1 8 No Yes No Yes 6 2009 Chris Johnson Tennessee Titans 16 358 2,006 14 5.6 125.4 No
Yes N / E No 7 2012 Adrian Peterson Minnesota Vikings 16 348 2,097 12 6.0 131.1 Yes Yes N / E No
</item 54>

<item 55>
Lac-Pythonga, Quebec
Lac-Pythonga is an unorganized territory in the Outaouais region of Quebec, Canada. It surrounds Lake Pythonga and is the largest of the five unorganized
territories in the La Vallée-de-la-Gatineau Regional County Municipality.
</item 55>

<item 56>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 56>

<item 57>
Lansdowne River
Lansdowne River, a watercourse of the Manning River catchment, is located in the Mid North Coast district of New South Wales, Australia.
</item 57>

<item 58>
Dead Horse Bay
Dead Horse Bay is a small water body off Barren Island, between the Gerritsen Inlet and Rockaway Inlet in the New York City borough of Brooklyn.
</item 58>

<item 59>
Darling Mills Creek
The Darling Mills Creek, an urban watercourse that is part of the Parramatta River catchment, is located in Greater Western Sydney, New South Wales, Australia.
</item 59>

<item 60>
Swift River (Teslin Lake)
The Swift River is a river that begins in Yukon Territory and flows southwest into British Columbia to its mouth at the east side of Teslin Lake on the Teslin
River system. The river drains the uppermost portion of the Cassiar Mountains and in its lower reaches traverses the Nisutlin Plateau, which lies along the east
side of Teslin Lake north of the mouth of the Jennings River, which is to the south of the Swift.
</item 60>

<item 61>
Pelican Rapids, Manitoba
Pelican Rapids is a community in the Canadian province of Manitoba. The Shoal River 65A Indian Reserve is adjacent to the community and is home to some members
of the Sapotaweyak Cree Nation.
</item 61>

<item 62>
USS Catbird (AM-68)
USS "Catbird" (AM-68) was the lead ship of her class of two naval trawlers, which were operated as minesweepers by the United States Navy during World War II.
</item 62>

<item 63>
Partridge Lake (BC-Yukon)
Partridge Lake is a lake in the Yukon and British Columbia, Canada that is part of the Bering Sea drainage basin. The primary inflow, at the south, and outflow,
at the north, is the Partridge River, which flows via Bennett Lake, the Nares River, Tagish Lake, the Tagish River and the Yukon River to the Bering Sea. A
secondary inflow, at the southwest, is Jones Creek.
</item 63>

<item 64>
Royal Parker
Royal Pollokoff (April 8, 1929 – January 8, 2016), better known by the stage name Royal Parker, was an American television personality. In a broadcasting career
spanning the 1940s–1990s, he appeared in various roles, becoming a staple on television screens in the Baltimore, Maryland, area.
</item 64>

<item 65>
USS Pegasus (PHM-1)
USS "Pegasus" (PHM-1) was the lead ship of her class of hydrofoils operated by the United States Navy. "Pegasus" class vessels were designed for high speed and
mobility, and carried a powerful armament for their size.
</item 65>

<item 66>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 66>

<item 67>
Gaskins Run
Gaskins Run is a tributary of the Susquehanna River in Montour County and Northumberland County, in Pennsylvania, in the United States. It is approximately long
and flows through Liberty Township, Montour County, Mahoning Township, Montour County. The watershed of the stream has an area of . At least one bridge crosses
the stream. It is considered to be both a Coldwater Fishery and a Migratory Fishery.
</item 67>

<item 68>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 68>

<item 69>
Frozen Run
Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township.
The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of
the watershed are impaired due to siltation. The stream has several unnamed tributaries.
</item 69>

<item 70>
Cedar Bayou
Cedar Bayou is a salt water channel on the Texas coast that separates San Jose Island from Matagorda Island. The pass serves as a water exchange between the
Gulf of Mexico and the San Antonio, Matagorda and Aransas Bay systems.
</item 70>

<item 71>
Duncan Lake (British Columbia)
Duncan Lake is a man-made reservoir lake in the Kootenay region of British Columbia, Canada, formed by Duncan Dam and about 45 km in length. It is fed by the
Duncan River, which forms part of the boundary between the Selkirk Mountains to the west and the Purcell Mountains to the east. Below Duncan Dam is the head of
Kootenay Lake.
</item 71>

<item 72>
Bras d'Or Yacht Club
The Bras d'Or Yacht Club is a yacht club in Baddeck, Nova Scotia. It is located on its namesake body of water, the Bras d'Or Lakes. The club was founded in
1904. Among its founding members were Gilbert Hovey Grosvenor, H. Percy Blanchard and Arthur Williams McCurdy. The clubhouse was constructed in 1913. Longtime
member J.A. McCurdy, while serving as Lieutenant Governor of Nova Scotia, donated the McCurdy Cup to the club. This cup serves as the club championship.
Alexander Graham Bell frequently attended club functions and even composed a song about it.
</item 72>

<item 73>
Potamogeton amplifolius
Potamogeton amplifolius, commonly known as largeleaf pondweed or broad-leaved pondweed, is an aquatic plant of North America. It grows in water bodies such as
lakes, ponds, and rivers, often in deep water.
</item 73>

<item 74>
Crabtree, Quebec
Crabtree is a municipality in the Lanaudière region of Quebec, Canada, part of the Joliette Regional County Municipality. It is located along the Ouareau River,
a right tributary of the L'Assomption River.
</item 74>

<item 75>
Pagan Creek Dike
Pagan Creek Dike is a historic causeway located at Lewes, Sussex County, Delaware. It is about 700 feet long, nine to ten feet wide at the top, constructed of
clay and loam piled atop a sand footing, which rests on marsh mud. In some places, the dike still rises about two feet above the level of the adjacent marsh. It
is dated to the mid- to late-17th century, and is one of the oldest surviving road structures in Delaware. It was apparently built by the Dutch settlers to
connect the Dutch West India Company fort with the hinterland beyond Pagan Creek.
</item 75>

<item 76>
Colville Lake (Northwest Territories)
Colville Lake is the 20th largest lake in Canada's Northwest Territories. The lake is located 100 km (62 mi) northwest of Great Bear Lake in the Sahtu Region.
The lake has a perimeter of 121 km (75 mi) and a net area of 416 km² (161 sq mi) and a total area of 439 km² (169 sq mi).
</item 76>

<item 77>
Francis Scott Key Bridge (Baltimore)
The Francis Scott Key Bridge, also known as the Outer Harbor Bridge or simply the Key Bridge, is a steel arch-shaped continuous through truss bridge spanning
the Patapsco River in Baltimore, Maryland, USA. The main span of is the third longest span of any continuous truss in the world. It is also the longest bridge
in the Baltimore area.
</item 77>

<item 78>
Oxley River
Oxley River, a perennial river of the Tweed River catchment, is located in the Northern Rivers region of New South Wales, Australia.
</item 78>

<item 79>
QF 3-pounder Hotchkiss
The QF 3-pounder Hotchkiss or in French use Canon Hotchkiss à tir rapide de 47 mm were a family of long-lived light naval guns introduced in 1886 to defend
against new, small and fast vessels such as torpedo boats and later submarines. There were many variants produced, often under license which ranged in length
from 32 to 50 calibers but 40 caliber was the most common version. They were widely used by the navies of a number of nations and often used by both sides in a
conflict. They were also used ashore as coastal defense guns and later as an anti-aircraft gun, whether on improvised or specialized HA/LA mounts.
</item 79>

<item 80>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 80>

<item 81>
Clearwater River (Quebec)
The Clearwater River (in French: Rivière à l'Eau Claire) is a river flowing on the east shore of Lake Guillaume-Delisle (formerly designated "Richmond Gulf"),
which empties into the Hudson Bay. The "Clearwater River" is located in Nunavik, in the west of the Labrador peninsula, in the administrative region of
Nord-du-Québec, in Quebec, in Canada. This river drains Clearwater Lake into Lac Guillaume-Delisle.
</item 81>

<item 82>
Little Crooked Run
Little Crooked Run is a tributary of Tomhicken Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North
Union Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. The
main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pottsville Formation and the main soil is the Hazleton soil.
</item 82>

<item 83>
Rudy Boesch
Boesch was born and raised in Rochester, New York, and enlisted in the United States Navy at age 17. He became a Underwater Demolition Team (UDT) Frogman in
1951, serving on two UDT Teams. He was chosen as one of the first SEALs, becoming Chief of the Boat of newly created SEAL Team TWO in 1962. Starting in 1968 and
1970, Boesch completed two combat deployments during the Vietnam War, where he earned the Bronze Star for heroic action. During that time and later, Boesch set
physical and operational standards at SEAL Team TWO. In 1987, he became Senior Enlisted Advisor for United States Special Operations Command. Designated the
"Bullfrog", the longest-serving SEAL still on active duty, Boesch achieved considerable renown within the force for his physical fitness training regimens and
his military appearance. After 45 years of continuous service, he retired from the Navy in 1990 as a Master Chief Petty Officer.
</item 83>

<item 84>
Potomac River
The Potomac River (/ pəˈtoʊmək / (listen)) is located along the mid-Atlantic Ocean coast of the United States and flows into the Chesapeake Bay. The river (main
stem and North Branch) is approximately 405 miles (652 km) long, with a drainage area of about 14,700 square miles (38,000 km). In terms of area, this makes the
Potomac River the fourth largest river along the Atlantic coast of the United States and the 21st largest in the United States. Over 5 million people live
within the Potomac watershed.
</item 84>

<item 85>
Ore Run
Ore Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson Township.
Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain Formation and the
Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, and the Oquaga association.
</item 85>

<item 86>
USS Reliable (SP-352)
USS "Reliable" (SP-352) was a boat or ship which the United States Navy at least considered for service during World War I. Although she received the section
patrol number 352, no record of her characteristics or service have been found.
</item 86>

<item 87>
Dark Run
Dark Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through Union Township.
The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class D Wild Trout Waters. Eight species of
fish inhabit the stream. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the main soil is the Leck Kill soil. The stream
has several unnamed tributaries.
</item 87>

<item 88>
Smith Island, Maryland
Smith Island is an island on the Chesapeake Bay, on the border of Maryland and Virginia territorial waters in the United States.
</item 88>

<item 89>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is 1,243 miles (2,000 km) long, and its largest tributary is the Snake River. Its drainage basin is roughly the size
of France and extends into seven US states and a Canadian province. The fourth - largest river in the United States by volume, the Columbia has the greatest
flow of any North American river entering the Pacific.
</item 89>

<item 90>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is long, and its largest tributary is the Snake River. Its drainage basin is roughly the size of France and extends
into seven US states and a Canadian province. The fourth-largest river in the United States by volume, the Columbia has the greatest flow of any North American
river entering the Pacific.
</item 90>

<item 91>
Maria River (Australia)
Maria River, a watercourse of the Hastings River catchment, is located in the Mid North Coast region of New South Wales, Australia.
</item 91>

<item 92>
Columbia Bar
The Columbia Bar, also frequently called the Columbia River Bar, is a system of bars and shoals at the mouth of the Columbia River spanning the U.S. states of
Oregon and Washington. The bar is about 3 miles (5 km) wide and 6 miles (10 km) long.
</item 92>

<item 93>
Bouvier Beale
Beale was born on February 13, 1922, in New York City, New York. He was the youngest son of Phelan Beale Sr. and his wife Edith Ewing Bouvier Beale (known as
"Big Edie"), daughter of his father's law partner, John Vernou Bouvier Jr. Beale grew up at Grey Gardens at 3 West End Road in the wealthy Georgica Pond
neighborhood in East Hampton on Long Island. Beale was known as "Buddy" to his friends and family. He attended Westminster School in Simsbury, Connecticut.
</item 93>

<item 94>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 94>

<item 95>
Mississippi River
The Mississippi River has the world's fourth - largest drainage basin (``watershed ''or`` catchment''). The basin covers more than 1,245,000 square miles
(3,220,000 km), including all or parts of 31 U.S. states and two Canadian provinces. The drainage basin empties into the Gulf of Mexico, part of the Atlantic
Ocean. The total catchment of the Mississippi River covers nearly 40% of the landmass of the continental United States. The highest point within the watershed
is also the highest point of the Rocky Mountains, Mount Elbert at 14,440 feet (4,400 m).
</item 95>

<item 96>
Province of Maryland
The Province of Maryland was an English and later British colony in North America that existed from 1632 until 1776, when it joined the other twelve of the
Thirteen Colonies in rebellion against Great Britain and became the U.S. state of Maryland. Its first settlement and capital was St. Mary's City, in the
southern end of St. Mary's County, which is a peninsula in the Chesapeake Bay and is also bordered by four tidal rivers.
</item 96>

<item 97>
Keedy House
The Keedy House is a historic home located at Boonsboro, Washington County, Maryland, United States. It is a -story home, three bays wide and two deep, built of
coursed gray stone about 1790. Also on the property is a small stone bank house with a two-story porch and a small stone springhouse.
</item 97>

<item 98>
PT boat
A PT boat (short for Patrol Torpedo boat) was a torpedo - armed fast attack craft used by the United States Navy in World War II. It was small, fast, and
inexpensive to build, valued for its maneuverability and speed but hampered at the beginning of the war by ineffective torpedoes, limited armament, and
comparatively fragile construction that limited some of the variants to coastal waters.
</item 98>

<item 99>
Wangat River
Wangat River, a perennial river of the Hunter River catchment, is located in the Hunter region of New South Wales, Australia.
</item 99>

<item 100>
List of tributaries of Catawissa Creek
Catawissa Creek is a long creek flowing into the Susquehanna River with 26 named tributaries, of which 19 are direct tributaries. The creek flows through
Luzerne, Schuylkill, and Columbia counties in Pennsylvania. The two shortest tributaries are approximately long, while the longest is about in length. The
tributaries include seventeen runs, six creeks, and three hollows (unnamed streams named after named valleys that they flow through). By length, the five
largest tributaries of Catawissa Creek are Little Catawissa Creek, Tomhicken Creek, Scotch Run, Beaver Run, and Messers Run. By watershed area, the five largest
tributaries are Tomhicken Creek, Little Catawissa Creek, Beaver Run, Scotch Run, and Messers Run.
</item 100>
=== END ITEM id=f53671593c8c4516 ===

=== ITEM id=394de4813b961a03 ===
Gold sentences and facts:
Sentence 0: Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth (d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the kings of England.
  Fact 0.0: Chivalry and the ethos of courtly love developed in royal and noble courts.
  Fact 0.1: This culture was expressed in the vernacular languages rather than Latin.
  Fact 0.2: This culture comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels.
  Fact 0.3: Often the stories were written down in the chansons de geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand.
  Fact 0.4: Secular and religious histories were also produced.
  Fact 0.5: Geoffrey of Monmouth (d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur.
  Fact 0.6: Otto von Freising (d. 1158) wrote Gesta Friderici Imperatoris, detailing the deeds of Emperor Frederick Barbarossa.
  Fact 0.7: William of Malmesbury (d. c. 1143) wrote Gesta Regum on the kings of England.
  Fact 0.8: Gesta Friderici Imperatoris and Gesta Regum were more clearly history than the other works.
Sentence 1: Like the rock on which Edinburgh Castle is built, it was formed by an extinct volcano system of Carboniferous age (lava samples have been dated at 341 to 335 million years old), which was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years), exposing rocky crags to the west and leaving a tail of material swept to the east. This is how the Salisbury Crags formed and became basalt cliffs between Arthur's Seat and the city centre. From some angles, Arthur's Seat resembles a lion couchant. Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.
  Fact 1.0: Arthur's Seat was formed by an extinct volcano system of Carboniferous age, like the rock on which Edinburgh Castle is built.
  Fact 1.1: Lava samples from the volcano system have been dated at 341 to 335 million years old.
  Fact 1.2: The volcano system was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years).
  Fact 1.3: The glacier exposed rocky crags to the west and left a tail of material swept to the east.
  Fact 1.4: The Salisbury Crags formed this way and became basalt cliffs between Arthur's Seat and the city centre.
  Fact 1.5: From some angles, Arthur's Seat resembles a lion couchant.
  Fact 1.6: Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.

Retrieved items:
<item 1>
King Arthur
The historical basis for the King Arthur legend has long been debated by scholars. One school of thought, citing entries in the Historia Brittonum (History of
the Britons) and Annales Cambriae (Welsh Annals), sees Arthur as a genuine historical figure, a Romano - British leader who fought against the invading Anglo -
Saxons some time in the late 5th to early 6th century. The Historia Brittonum, a 9th - century Latin historical compilation attributed in some late manuscripts
to a Welsh cleric called Nennius, contains the first datable mention of King Arthur, listing twelve battles that Arthur fought. These culminate in the Battle of
Badon, where he is said to have single - handedly killed 960 men. Recent studies, however, question the reliability of the Historia Brittonum.
</item 1>

<item 2>
Arthur's Seat
Like the rock on which Edinburgh Castle is built, it was formed by an extinct volcano system of Carboniferous age (lava samples have been dated at 341 to 335
million years old), which was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years), exposing rocky
crags to the west and leaving a tail of material swept to the east. This is how the Salisbury Crags formed and became basalt cliffs between Arthur's Seat and
the city centre. From some angles, Arthur's Seat resembles a lion couchant. Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.
</item 2>

<item 3>
Julius Caesar's invasions of Britain
In the course of his Gallic Wars, Julius Caesar invaded Britain twice: in 55 and 54 BC. The first invasion, in late summer, was unsuccessful, gaining the Romans
little else besides a beachhead on the coast of Kent. The second invasion achieved more: the Romans installed a king, Mandubracius, who was friendly to Rome,
and they forced the submission of Mandubracius's rival, Cassivellaunus. No territory was conquered and held for Rome; instead, all Roman - occupied territory
was restored to the allied Trinovantes, along with the promised tribute of the other tribes in what is now eastern England.
</item 3>

<item 4>
Eldol
Eldol () is a legendary king of Britain in Geoffrey of Monmouth's c. 1136 work "Historia Regum Britanniae" ("The History of the Kings of Britain").
</item 4>

<item 5>
Volcano
Scientists usually consider a volcano to be erupting or likely to erupt if it is currently erupting, or showing signs of unrest such as unusual earthquake
activity or significant new gas emissions. Most scientists consider a volcano active if it has erupted in the last 10,000 years (Holocene times) -- the
Smithsonian Global Volcanism Program uses this definition of active. Most volcanoes are situated on the Pacific Ring of Fire. An estimated 500 million people
live near active volcanoes.
</item 5>

<item 6>
Roman conquest of Britain
The Roman conquest of Britain was a gradual process, beginning effectively in AD 43 under Emperor Claudius, whose general Aulus Plautius served as first
governor of Roman Britain (Latin: Britannia). Great Britain had already frequently been the target of invasions, planned and actual, by forces of the Roman
Republic and Roman Empire. In common with other regions on the edge of the empire, Britain had enjoyed diplomatic and trading links with the Romans in the
century since Julius Caesar's expeditions in 55 and 54 BC, and Roman economic and cultural influence was a significant part of the British late pre-Roman Iron
Age, especially in the south.
</item 6>

<item 7>
Mount Hood
The last three eruptions at Mount Hood occurred within the past 1,800 years from vents high on the southwest flank and produced deposits that were distributed
primarily to the south and west along the Sandy and Zigzag rivers. The last eruptive period took place around 220 to 170 years ago, when dacitic lava domes,
pyroclastic flows and mudflows were produced without major explosive eruptions. The prominent Crater Rock just below the summit is hypothesized to be the
remains of one of these now - eroded domes. This period includes the last major eruption of 1781 to 1782 with a slightly more recent episode ending shortly
before the arrival of the explorers Lewis and Clark in 1805. The latest minor eruptive event occurred in August 1907.
</item 7>

<item 8>
Peredurus
Peredurus () is a legendary king of the Britons in Geoffrey of Monmouth's pseudohistorical chronicle "Historia Regum Britanniae". According to Geoffrey, he was
the youngest son of King Morvidus and brother of Gorbonianus, Archgallo, Elidurus, and Ingenius.
</item 8>

<item 9>
Great Britain
After the Anglo - Saxon period, Britain was used as a historical term only. Geoffrey of Monmouth in his pseudohistorical Historia Regum Britanniae (c. 1136)
refers to the island as Britannia major (``Greater Britain ''), to distinguish it from Britannia minor (`` Lesser Britain''), the continental region which
approximates to modern Brittany, which had been settled in the fifth and sixth centuries by migrants from Britain. The term Great Britain was first used
officially in 1474, in the instrument drawing up the proposal for a marriage between Cecily the daughter of Edward IV of England, and James the son of James III
of Scotland, which described it as ``this Nobill Isle, callit Gret Britanee ''. It was used again in 1604, when King James VI and I styled himself`` King of
Great Brittaine, France and Ireland''.
</item 9>

<item 10>
Yellowstone Caldera
The caldera formed during the last of three supereruptions over the past 2.1 million years: the Huckleberry Ridge eruption 2.1 million years ago (which created
the Island Park Caldera and the Huckleberry Ridge Tuff); the Mesa Falls eruption 1.3 million years ago (which created the Henry's Fork Caldera and the Mesa
Falls Tuff); and the Lava Creek eruption approximately 630,000 years ago (which created the Yellowstone Caldera and the Lava Creek Tuff).
</item 10>
=== END ITEM id=394de4813b961a03 ===
