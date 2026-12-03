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

=== ITEM id=bac35614749dbc46 ===
Gold sentences and facts:
Sentence 0: The Puerto Rico Trench is located on the boundary between the Caribbean Sea and the Atlantic Ocean. The oceanic trench is associated with a complex transition between the Lesser Antilles subduction zone to the south and the major transform fault zone or plate boundary, which extends west between Cuba and Hispaniola through the Cayman Trench to the coast of Central America. The trench is 800 kilometres (497 mi) long and has a maximum depth of 8,648 metres (28,373 ft) or 5.373 miles at Milwaukee Deep, which is the deepest point in the Atlantic Ocean and the deepest point not in the Pacific Ocean.
  Fact 0.0: The Puerto Rico Trench is located on the boundary between the Caribbean Sea and the Atlantic Ocean.
  Fact 0.1: The Puerto Rico Trench is associated with a complex transition between the Lesser Antilles subduction zone to the south and the major transform fault zone or plate boundary.
  Fact 0.2: The major transform fault zone or plate boundary extends west between Cuba and Hispaniola through the Cayman Trench to the coast of Central America.
  Fact 0.3: The Puerto Rico Trench is 800 kilometres (497 mi) long.
  Fact 0.4: The Puerto Rico Trench has a maximum depth of 8,648 metres (28,373 ft) or 5.373 miles.
  Fact 0.5: The maximum depth of the Puerto Rico Trench is at Milwaukee Deep.
  Fact 0.6: Milwaukee Deep is the deepest point in the Atlantic Ocean.
  Fact 0.7: Milwaukee Deep is the deepest point not in the Pacific Ocean.
Sentence 1: Winchester is a city in and the county seat of Scott County, Illinois, United States. The population was 1,650 at the 2000 census. Winchester is part of the Jacksonville Micropolitan Statistical Area.
  Fact 1.0: Winchester is a city in Scott County, Illinois, United States.
  Fact 1.1: Winchester is the county seat of Scott County, Illinois.
  Fact 1.2: The population of Winchester was 1,650 at the 2000 census.
  Fact 1.3: Winchester is part of the Jacksonville Micropolitan Statistical Area.
Sentence 2: Virginia has a total area of , including of water, making it the 35th-largest state by area. Virginia is bordered by Maryland and Washington, D.C. to the north and east; by the Atlantic Ocean to the east; by North Carolina to the south; by Tennessee to the southwest; by Kentucky to the west; and by West Virginia to the north and west. Virginia's boundary with Maryland and Washington, D.C. extends to the low-water mark of the south shore of the Potomac River. The southern border is defined as the 36° 30′ parallel north, though surveyor error led to deviations of as much as three arcminutes. The border with Tennessee was not settled until 1893, when their dispute was brought to the U.S. Supreme Court.
  Fact 2.0: Virginia is the 35th-largest state by area.
  Fact 2.1: Virginia is bordered by Maryland and Washington, D.C. to the north and east.
  Fact 2.2: Virginia is bordered by the Atlantic Ocean to the east.
  Fact 2.3: Virginia is bordered by North Carolina to the south.
  Fact 2.4: Virginia is bordered by Tennessee to the southwest.
  Fact 2.5: Virginia is bordered by Kentucky to the west.
  Fact 2.6: Virginia is bordered by West Virginia to the north and west.
  Fact 2.7: Virginia's boundary with Maryland and Washington, D.C. extends to the low-water mark of the south shore of the Potomac River.
  Fact 2.8: The southern border of Virginia is defined as the 36° 30′ parallel north.
  Fact 2.9: Surveyor error led to deviations of as much as three arcminutes in the southern border of Virginia.
  Fact 2.10: The border between Virginia and Tennessee was not settled until 1893.
  Fact 2.11: The Virginia-Tennessee border dispute was brought to the U.S. Supreme Court.
Sentence 3: The Daniel Dean Trial of Scott County, Virginia was a trial that took place in the town of Estiville (Gate City), Virginia in July 1877. What makes this trial unique is that it was the first and only time that an individual was convicted of murder in the state of Virginia based solely on circumstantial evidence.
  Fact 3.0: The Daniel Dean Trial was a trial of Scott County, Virginia.
  Fact 3.1: The Daniel Dean Trial took place in the town of Estiville (Gate City), Virginia in July 1877.
  Fact 3.2: The Daniel Dean Trial is unique because it was the first and only time an individual was convicted of murder in the state of Virginia based solely on circumstantial evidence.

Retrieved items:
<item 1>
Upper Klamath Lake
Upper Klamath Lake (sometimes called Klamath Lake) (Klamath:? ews, ``lake '') is a large, shallow freshwater lake east of the Cascade Range in south - central
Oregon in the United States. The largest body of fresh water by surface area in Oregon, it is approximately 25 miles (40 km) long and 8 miles (13 km) wide and
extends northwest from the city of Klamath Falls. It sits at an average elevation of 4,140 feet (1,260 m).
</item 1>

<item 2>
Mount Wilkinson
Mount Wilkinson is a low mountain immediately north-northwest of and directly overlooking downtown Vinings, in southeast Cobb County, Georgia, USA. Although it
rises significantly from the surrounding terrain, it is actually at or slightly below the average elevation for the region, as it is in the Chattahoochee River
valley. Formerly called Signal Mountain, today it is commonly known as Vinings Mountain.
</item 2>

<item 3>
Pennsylvania
Pennsylvania is the 33rd - largest state by area, and the 6th-most populous state according to the last official US census count in 2010. It is the 9th-most
densely populated of the 50 states. Pennsylvania's two most populous cities are Philadelphia (1,567,872), and Pittsburgh (303,625). The state capital and its
10th largest city is Harrisburg. Pennsylvania has 140 miles (225 km) of waterfront along Lake Erie and the Delaware Estuary.
</item 3>

<item 4>
East Lake (Oregon)
East Lake is one of the twin lakes that occupy part of the Newberry Crater or caldera in Central Oregon, United States. It is located in the Deschutes National
Forest near the city of La Pine. The caldera was formed over 500,000 years ago from volcanic eruptions. East Lake's water comes from snow melt, rain fall, and
hot springs only. The average depth is , at the deepest point, and covers . East Lake is about higher in elevation and is to the east of its twin, Paulina Lake.
</item 4>

<item 5>
Hunts Run
Hunts Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson
Township. Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain
Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, the Morris
association, and the Oquaga association.
</item 5>

<item 6>
Silver Lake (Harrisville, New Hampshire)
Silver Lake is a water body located in Cheshire County in southwestern New Hampshire, United States, in the towns of Harrisville and Nelson. Water from Silver
Lake flows via Minnewawa Brook and The Branch to the Ashuelot River, a tributary of the Connecticut River.
</item 6>

<item 7>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 7>

<item 8>
List of extreme points of the United States
Utqiaġvik, Alaska 71 ° 17 ′ 44 ''N 156 ° 45 ′ 59'' W ﻿ / ﻿ 71.29556 ° N 156.76639 ° W ﻿ / 71.29556; - 156.76639 ﻿ (Barrow) -- northernmost incorporated place in
all U.S. territory, population about 4,000
</item 8>

<item 9>
Newport News, Virginia
Newport News is included in the Hampton Roads metropolitan area. It is at the southeastern end of the Virginia Peninsula, on the northern shore of the James
River extending southeast from Skiffe's Creek along many miles of waterfront to the river's mouth at Newport News Point on the harbor of Hampton Roads. The area
now known as Newport News was once a part of Warwick County. Warwick County was one of the eight original shires of Virginia, formed by the House of Burgesses
in the British Colony of Virginia by order of King Charles I in 1634. The county was largely composed of farms and undeveloped land until almost 250 years
later.
</item 9>

<item 10>
Watson Island (British Columbia)
Watson Island is an island in the Queen Charlotte Strait region of the Central Coast of British Columbia, Canada, located to the north of North Broughton Island
in the entrance to Mackenzie Sound.
</item 10>

<item 11>
Doe Hill, Virginia
Doe Hill is an unincorporated community in Highland County, Virginia, United States. Doe Hill is located southwest of the border with West Virginia on State
Route 654. Doe Hill has a post office with ZIP code 24433. The community was named for the great number of does that could be seen in the nearby hills in
earlier times.
</item 11>

<item 12>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 12>

<item 13>
Glade Hill, Virginia
Glade Hill (also known as Gladehill) is an unincorporated community in Franklin County, Virginia, United States. Glade Hill is located on Virginia State Route
40 east of Rocky Mount. Glade Hill has a post office with ZIP code 24092, which opened on April 1, 1837.
</item 13>

<item 14>
Claridon, Marion County, Ohio
Claridon is an unincorporated community in Marion County, Ohio, United States. Claridon is located on Ohio State Route 95, east of Marion, between Marion and
Mt. Gilead. The community is served by River Valley Local School District.
</item 14>

<item 15>
Richmond, Virginia
Richmond's original street grid, laid out in 1737, included the area between what are now Broad, 17th, and 25th Streets and the James River. Modern Downtown
Richmond is located slightly farther west, on the slopes of Shockoe Hill. Nearby neighborhoods include Shockoe Bottom, the historically significant and
low-lying area between Shockoe Hill and Church Hill, and Monroe Ward, which contains the Jefferson Hotel. Richmond's East End includes neighborhoods like
rapidly gentrifying Church Hill, home to St. John's Church, as well as poorer areas like Fulton, Union Hill, and Fairmont, and public housing projects like
Mosby Court, Whitcomb Court, Fairfield Court, and Creighton Court closer to Interstate 64.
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
Ore Run
Ore Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson Township.
Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain Formation and the
Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, and the Oquaga association.
</item 17>

<item 18>
Puerto Rico Trench
The Puerto Rico Trench is located on the boundary between the Caribbean Sea and the Atlantic Ocean. The oceanic trench is associated with a complex transition
between the Lesser Antilles subduction zone to the south and the major transform fault zone or plate boundary, which extends west between Cuba and Hispaniola
through the Cayman Trench to the coast of Central America. The trench is 800 kilometres (497 mi) long and has a maximum depth of 8,648 metres (28,373 ft) or
5.373 miles at Milwaukee Deep, which is the deepest point in the Atlantic Ocean and the deepest point not in the Pacific Ocean.
</item 18>

<item 19>
List of U.S. states and territories by elevation
Which state or territory is ``highest ''and`` lowest'' is determined by the definition of ``high ''and`` low''. For instance, Alaska could be regarded as the
highest state because Denali, at 20,310 feet (6,190.5 m), is the highest point in the United States. However, Colorado, with the highest mean elevation of any
state as well as the highest low point, could also be considered a candidate for ``highest state ''. Determining which state is`` lowest'' is equally
problematic. California contains the Badwater Basin in Death Valley, at 279 feet (85 m) below sea level, the lowest point in the United States; while Florida
has the lowest high point, and Delaware has the lowest mean elevation. Florida is also the flattest state, with the smallest difference between its highest and
lowest points.
</item 19>

<item 20>
Frozen Run
Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township.
The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of
the watershed are impaired due to siltation. The stream has several unnamed tributaries.
</item 20>

<item 21>
San Francisco Bay Area
The ``East Bay ''is the densest region of the Bay Area outside of San Francisco and includes cities and towns in Alameda and Contra Costa counties, centered
around Oakland. As one of the larger subregions, the East Bay includes a variety of enclaves, including the suburban Tri-Valley area and the highly urban
western part of the subregion that runs alongside the bay. The`` Peninsula'' subregion includes the cities and towns on the San Francisco Peninsula, excluding
the titular city of San Francisco. Its eastern half, which runs alongside the Bay, is highly populated while its less populated western coast traces the
coastline of the Pacific Ocean and is known for its open space and hiking trails. Roughly coinciding with the borders of San Mateo county, it also includes the
northwestern Santa Clara county cities of Palo Alto, Mountain View, and Los Altos. The ``South Bay ''includes all of the rest of the cities in Santa Clara
county, centered around San Jose, the largest city in Northern California. It is roughly synonymous with Silicon Valley due to its high concentration of tech
companies, although the industry also has a significant presence in the rest of the Bay Area.
</item 21>

<item 22>
Crowley Lake
Crowley Lake is a reservoir on the upper Owens River in southern Mono County, California, in the United States. Crowley Lake is 15 miles south of Mammoth Lakes.
</item 22>

<item 23>
Huntington Lake
Huntington Lake is a reservoir in Fresno County, California on Big Creek, located in the Sierra Nevada at an elevation of 2,120 meters (6955 ft). Several
smaller streams also flow into the lake and it receives additional water from the underground tunnels of Southern California Edison's Big Creek hydroelectric
project. Water from the lake flows into Big Creek, but some is diverted by underground tunnels to the Eastwood Powerhouse, which discharges into Shaver Lake.
</item 23>

<item 24>
Kashinka Hollow
Kashinka Hollow is a tributary of East Branch Briar Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through
Briar Creek Township. Its watershed has an area of . The median pH of the stream is 7.565. It has the lowest visual assessment score of any stream in the Briar
Creek watershed. The stream's watershed lies over limestone, shale, siltstone, and mudstone.
</item 24>

<item 25>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 25>

<item 26>
Contoocook Lake
Contoocook Lake () is a water body located in Cheshire County in southwestern New Hampshire, United States, in the towns of Jaffrey and Rindge. The lake, along
with Pool Pond, forms the headwaters of the Contoocook River, which flows north to the Merrimack River in Penacook, New Hampshire.
</item 26>

<item 27>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 27>

<item 28>
Jolly Jack's Lost Mine
Jolly Jack's Lost Mine is a legend about a hidden placer mine supposed to be located in the Boundary Country of British Columbia. The mine has been written
about by local historians and various magazines. Many have searched for the lost placer mine of Jolly Jack. It is a local legend in the Boundary Country.
</item 28>

<item 29>
Southampton
Southampton (i/saʊθˈæmptən, -hæmptən/) is the largest city in the ceremonial county of Hampshire on the south coast of England, and is situated 75 miles (121
km) south-west of London and 19 miles (31 km) north-west of Portsmouth. Southampton is a major port and the closest city to the New Forest. It lies at the
northernmost point of Southampton Water at the confluence of the River Test and River Itchen, with the River Hamble joining to the south of the urban area. The
city, which is a unitary authority, has an estimated population of 253,651. The city's name is sometimes abbreviated in writing to "So'ton" or "Soton", and a
resident of Southampton is called a Sotonian.
</item 29>

<item 30>
Xingning Basin
Xingning Basin, located in Xingning, China, is the largest basin in east Guangdong province. It spans 302 km. Ostracode fossils from at least a dozen species in
ten genera have been found there, from both the Early and Late Cretaceous.
</item 30>

<item 31>
Upper Town, California
Upper Town is an unincorporated community in Mono County, California. It is located about northeast of Bridgeport, at an elevation of 8061 feet (2457 m).
</item 31>

<item 32>
WXBX
WXBX is an Oldies formatted broadcast radio station (95.3 FM) licensed to Rural Retreat, Virginia, serving the Wytheville and Wythe County, Virginia area. WXBX
is owned and operated by Three Rivers Media Corporation.
</item 32>

<item 33>
Winchester, Illinois
Winchester is a city in and the county seat of Scott County, Illinois, United States. The population was 1,650 at the 2000 census. Winchester is part of the
Jacksonville Micropolitan Statistical Area.
</item 33>

<item 34>
Winyah Bay
Winyah Bay is a coastal estuary that is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River in Georgetown County, in
eastern South Carolina. Its name comes from the Winyaw, who used to inhabit the region during the eighteenth century. The historic port city of Georgetown is
located on the bay, and the bay generally serves as the terminating point for the Grand Strand.
</item 34>

<item 35>
Falling Waters, West Virginia
Falling Waters is a census-designated place (CDP) on the Potomac River in Berkeley County, West Virginia. It is located along Williamsport Pike (US 11) north of
Martinsburg. According to the 2010 census, Falling Waters has a population of 876. An 1887 "Scientific American" article claimed that the first U.S. railroad
was built in Falling Waters in 1814.
</item 35>

<item 36>
Woodland Beach, Delaware
Woodland Beach is an unincorporated community in Kent County, Delaware, United States. Woodland Beach is along the Delaware Bay east of Smyrna at the eastern
terminus of Delaware Route 6. The Woodland Beach Wildlife Area is located in Woodland Beach.
</item 36>

<item 37>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 37>

<item 38>
Lake Superior
Lake Superior is the largest of the Great Lakes of North America. The lake is shared by the Canadian province of Ontario to the north, the US state of Minnesota
to the west, and Wisconsin and the Upper Peninsula of Michigan to the south. It is generally considered the largest freshwater lake in the world by surface
area. It is the world's third - largest freshwater lake by volume and the largest by volume in North America. The furthest north and west of the Great Lakes
chain, Superior has the highest elevation and drains into the St. Mary's River.
</item 38>

<item 39>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 39>

<item 40>
Delaware Route 404
Delaware Route 404 (DE 404) is a major state highway in Sussex County, Delaware that spans the width of the state. DE 404's western terminus is at the Maryland
border northwest of Bridgeville, where it continues as Maryland Route 404 (MD 404), and its eastern terminus is at the Five Points intersection with U.S. Route
9 (US 9), DE 1, and US 9 Business (US 9 Bus.). The route passes through rural areas as well as the towns of Bridgeville and Georgetown. DE 404 runs concurrent
with DE 18 from east of Bridgeville to Georgetown and with US 9 from Georgetown to Five Points. DE 404 has a business route, DE 404 Bus., that passes through
Bridgeville and a truck route, DE 404 Truck, that bypasses Georgetown. DE 404, along with MD 404, serves as a major route connecting the Chesapeake Bay Bridge
and the Baltimore-Washington Metropolitan Area with the Delaware Beaches.
</item 40>

<item 41>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 41>

<item 42>
Penryn, California
Penryn (Washo: pénwin ) is a census-designated place in Placer County, California, in the United States. Geographic location is . Penryn is located northeast of
Rocklin. The community's ZIP code is 95663 and the area code 916. The population was 831 at the 2010 census.
</item 42>

<item 43>
Territorial waters
Territorial waters or a territorial sea, as defined by the 1982 United Nations Convention on the Law of the Sea, is a belt of coastal waters extending at most
12 nautical miles (22.2 km; 13.8 mi) from the baseline (usually the mean low - water mark) of a coastal state. The territorial sea is regarded as the sovereign
territory of the state, although foreign ships (civilian) are allowed innocent passage through it, or transit passage for straits; this sovereignty also extends
to the airspace over and seabed below. Adjustment of these boundaries is called, in international law, maritime delimitation.
</item 43>

<item 44>
Howard Mill, California
Howard Mill (also, Howard Mill Station) is a former settlement in Lake County, California. It was located southwest of Three Crossing, at an elevation of 3514
feet (1071 m). Howard Mill still appeared on maps as of 1951.
</item 44>

<item 45>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 45>

<item 46>
Weldon, California
Weldon is a census-designated place (CDP) in Kern County, California, United States. It sits at the southeast tip of Lake Isabella. Weldon is located
east-southeast of Wofford Heights, at an elevation of . The population was 2,642 at the 2010 census, up from 2,387 at the 2000 census.
</item 46>

<item 47>
White Stone, Virginia
White Stone is a town in Lancaster County, Virginia, United States. The population was 352 at the 2010 census. The name "White Stone" refers to the
accumulations of white stones in the area's waterways. The stones were dumped there in the colonial era by British ships that dumped their stone ballast to make
room for cargo like tobacco to carry back to England.
</item 47>

<item 48>
Lake District
The Lake District is located entirely within the county of Cumbria. All the land in England higher than 3,000 feet (914 m) above sea level lies within the
National Park, including Scafell Pike, the highest mountain in England. It also contains the deepest and longest bodies of water in England, Wast Water and
Windermere.
</item 48>

<item 49>
South Channel
South Channel is a small channel in the United States located in Massachusetts Bay near Boston, Massachusetts. It runs alongside Devils Back and Aldridge Ledge
from northeast of Ram Head to the western coast of Commissioners Ledge.
</item 49>

<item 50>
Lake District
It is located entirely within the county of Cumbria, and all the land in England higher than 3,000 feet (910 m) above sea level lies within the National Park,
including Scafell Pike, the highest mountain in England. It also contains the deepest and longest bodies of water in England, respectively Wast Water and
Windermere.
</item 50>

<item 51>
Holden (Verran)
Holden is a lake in the municipality of Verran in Trøndelag county, Norway. It is located about west of the village of Malm and about north of the village of
Follafoss. The lake has a dam on the southern end to control the water for hydroelectric power. The lake flows out into the Follaelva river which flows into the
Trondheimsfjord at the village of Follafoss.
</item 51>

<item 52>
Dark Run
Dark Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through Union Township.
The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class D Wild Trout Waters. Eight species of
fish inhabit the stream. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the main soil is the Leck Kill soil. The stream
has several unnamed tributaries.
</item 52>

<item 53>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 53>

<item 54>
Virginia
Virginia has a total area of , including of water, making it the 35th-largest state by area. Virginia is bordered by Maryland and Washington, D.C. to the north
and east; by the Atlantic Ocean to the east; by North Carolina to the south; by Tennessee to the southwest; by Kentucky to the west; and by West Virginia to the
north and west. Virginia's boundary with Maryland and Washington, D.C. extends to the low-water mark of the south shore of the Potomac River. The southern
border is defined as the 36° 30′ parallel north, though surveyor error led to deviations of as much as three arcminutes. The border with Tennessee was not
settled until 1893, when their dispute was brought to the U.S. Supreme Court.
</item 54>

<item 55>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 55>

<item 56>
Dillon Beach, California
Dillon Beach is a census-designated place (CDP) in Marin County, California, United States. Dillon Beach is located west of Tomales, at an elevation of 89 feet
(27 m). The population was 283 at the 2010 census. Dillon Beach was named after the founder, George Dillon, who settled there in 1858. The area includes a
public access beach, as well as a private beach resort, the only private beach in California.
</item 56>

<item 57>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 57>

<item 58>
New York City
New York City is located on one of the world's largest natural harbors, and the boroughs of Manhattan and Staten Island are (primarily) coterminous with islands
of the same names, while Queens and Brooklyn are located at the west end of the larger Long Island, and The Bronx is located at the southern tip of New York
State's mainland. This situation of boroughs separated by water led to the development of an extensive infrastructure of bridges and tunnels. Nearly all of the
city's major bridges and tunnels are notable, and several have broken or set records.
</item 58>

<item 59>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 59>

<item 60>
Worthington, Ohio
Worthington is a city in Franklin County, Ohio, United States, and is a northern suburb of the larger Columbus. The population was 13,575 at the 2010 census.
The city was founded in 1803 by the Scioto Company led by James Kilbourne, who was later elected to the United States House of Representatives, and named in
honor of Thomas Worthington, who later became governor of Ohio.
</item 60>

<item 61>
Wheatland, California
Wheatland is the second-largest city by population in Yuba County, California, United States. The population was 3,456 at the 2010 census, up from 2,275 at the
2000 census. Wheatland is located southeast of Marysville.
</item 61>

<item 62>
San Juan, Puerto Rico
San Juan is located along the north - eastern coast of Puerto Rico. It lies south of the Atlantic Ocean; north of Caguas and Trujillo Alto; east of and
Guaynabo; and west of Carolina. The city occupies an area of 76.93 square miles (199.2 km), of which, 29.11 square miles (75.4 km) (37.83%) is water. San Juan's
main water bodies are San Juan Bay and two natural lagoons, the Condado and San José.
</item 62>

<item 63>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 63>

<item 64>
Wollaston Peninsula
The Wollaston Peninsula (previously, Wollaston Land) is a west-pointing peninsula located on southwestern Victoria Island, Canada. It is bordered by Prince
Albert Sound to the north, Amundsen Gulf to the west and Dolphin and Union Strait to the south. Most of the peninsula lies in Nunavut's Kitikmeot Region but a
smaller portion lies within the Northwest Territories's Inuvik Region. The peninsula is long, and between wide. Its westernmost point is Cape Baring.
</item 64>

<item 65>
Somes Bar, California
Somes Bar or Sommes Bar, is an unincorporated community in Siskiyou County, California, United States. Somes Bar is located on the Salmon River northwest of
Forks of Salmon. Somes Bar has a post office with ZIP code 95568, which opened in 1875. Somes Bar is named after George Somes, who found gold in the area in
1850. It was first located within Klamath County, California until it was absorbed by Siskiyou County when Klamath County was dissolved.
</item 65>

<item 66>
Walker Pond
Walker Pond is a body of water in Sturbridge, Massachusetts, situated off Route 49 on the way to Wells State Park.
</item 66>

<item 67>
Ocean City, New Jersey
Known as a family - oriented seaside resort, Ocean City has prohibited the sale of alcoholic beverages within its limits since its founding in 1879, offering
miles of guarded beaches, a boardwalk that stretches for 2.5 miles (4.0 km), and a downtown shopping and dining district.
</item 67>

<item 68>
Potomac River
The Potomac River (/ pəˈtoʊmək / (listen)) is located along the mid-Atlantic Ocean coast of the United States and flows into the Chesapeake Bay. The river (main
stem and North Branch) is approximately 405 miles (652 km) long, with a drainage area of about 14,700 square miles (38,000 km). In terms of area, this makes the
Potomac River the fourth largest river along the Atlantic coast of the United States and the 21st largest in the United States. Over 5 million people live
within the Potomac watershed.
</item 68>

<item 69>
Coles Creek (Pennsylvania)
Coles Creek (also known as Cole's Creek) is a tributary of Fishing Creek, in Columbia County, Pennsylvania and Sullivan County, Pennsylvania, in the United
States. It is long and is the first named tributary of Fishing Creek downstream of where East Branch Fishing Creek and West Branch Fishing Creek meet to form
Fishing Creek. The creek is on the edge of Columbia County and parts of its watershed are in Luzerne County.
</item 69>

<item 70>
Indianford, Wisconsin
Indianford (also Fosters Ferry, Fulton Center, Indian Ford, Morses Landing) is an unincorporated community located in the town of Fulton in Rock County,
Wisconsin, United States, on the Rock River. The Rock River is dammed at Indianford; this creates Lake Koshkonong upstream from the dam.
</item 70>

<item 71>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 71>

<item 72>
Whitmore Hot Springs, California
Whitmore Hot Springs (formerly, Whitmore Tubs and Whitmore Tub Spring) is an unincorporated community in Mono County, California. It is located in the Long
Valley north-northeast of Mount Morrison, at an elevation of .
</item 72>

<item 73>
Eastern Shores (North Miami Beach)
Eastern Shores is a neighborhood within the city of North Miami Beach in Miami-Dade County, Florida, United States. It is located about north of Miami, just
south of the city of Aventura.
</item 73>

<item 74>
Old Mammoth, California
Old Mammoth is a former unincorporated community now incorporated in Mammoth Lakes in Mono County, California. It lies at an elevation of 8015 feet (2443 m).
</item 74>

<item 75>
South Portsmouth, Kentucky
South Portsmouth is an unincorporated community in Greenup County, Kentucky, United States. South Portsmouth is located on the Ohio River across from
Portsmouth, Ohio and west of South Shore, Kentucky. Kentucky Route 8 passes through the community.
</item 75>

<item 76>
Smith Island, Maryland
Smith Island is an island on the Chesapeake Bay, on the border of Maryland and Virginia territorial waters in the United States.
</item 76>

<item 77>
Southampton
The River Test runs along the western border of the city, separating it from the New Forest. There are bridges over the Test from Southampton, including the
road and rail bridges at Redbridge in the south and the M27 motorway to the north. The River Itchen runs through the middle of the city and is bridged in
several places. The northernmost bridge, and the first to be built, is at Mansbridge, where the A27 road crosses the Itchen. The original bridge is closed to
road traffic, but is still standing and open to pedestrians and cyclists. The river is bridged again at Swaythling, where Woodmill Bridge separates the tidal
and non tidal sections of the river. Further south is Cobden Bridge which is notable as it was opened as a free bridge (it was originally named the Cobden Free
Bridge), and was never a toll bridge. Downstream of the Cobden Bridge is the Northam Railway Bridge, then the Northam Road Bridge, which was the first major
pre-stressed concrete bridge to be constructed in the United Kingdom. The southernmost, and newest, bridge on the Itchen is the Itchen Bridge, which is a toll
bridge.
</item 77>

<item 78>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 78>

<item 79>
Eureka Marsh
Eureka Marsh ("previously known as Palco Marsh") is an area adjacent to Humboldt Bay on the coast of the Pacific Ocean in Humboldt County, California.
</item 79>

<item 80>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 80>

<item 81>
Shark River Inlet
The Shark River Inlet is an inlet that connects the Atlantic Ocean with the Shark River, located entirely in Monmouth County, New Jersey, United States. The
Shark River Inlet acts as a border between the towns of Belmar and Avon-by-the-Sea at the Atlantic Ocean. The Shark River Inlet is the only river inlet
exclusively in Monmouth County that drains directly into the Atlantic Ocean; the Shrewsbury and Navesink rivers drain into Sandy Hook Bay (part of the much
larger Lower New York Bay), and the Manasquan River is shared with Ocean County.
</item 81>

<item 82>
Wölfersheim
Wölfersheim is a municipality in the Wetteraukreis in Hessen, Germany. It is located approximately 34 kilometers north of Frankfurt am Main.
</item 82>

<item 83>
Winding Gulf, West Virginia
Winding Gulf is an unincorporated community in Raleigh County, West Virginia, United States. Winding Gulf is located on Winding Gulf south of Sophia.
</item 83>

<item 84>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 84>

<item 85>
Gold Hill, North Carolina
Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River
and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
</item 85>

<item 86>
Shostakovich Peninsula
Shostakovich Peninsula is an ice-covered peninsula lying north of Stravinsky Inlet and extending into Bach Ice Shelf in southern Alexander Island, Antarctica.
The peninsula was first mapped by Directorate of Overseas Surveys from satellite imagery of Antarctica supplied by U.S. National Aeronautics and Space
Administration in cooperation with U.S. Geological Survey. Named by United Kingdom Antarctic Place-Names Committee after Dmitri Shostakovich, Russian composer
(1906-1975). Shostakovich Peninsula is one of the eight peninsulas of Alexander Island.
</item 86>

<item 87>
San Francisco Bay Area
The`` North Bay'' includes Marin, Sonoma, Napa, and Solano counties, and is the largest and least populated subregion. The western counties of Marin and Sonoma
are encased by the Pacific Ocean on the west and the bay on the east, and are characterized by its mountainous and woody terrain. Sonoma and Napa counties are
known internationally for their grape vineyards and wineries, and Solano county to the east, centered around Vallejo, is the fastest growing region in the Bay
Area.
</item 87>

<item 88>
Wassaw Sound
Wassaw Sound is a bay of the Atlantic Ocean on the coast of Georgia, United States near Savannah at the mouth of the Wilmington River.
</item 88>

<item 89>
Stinson Beach, California
Stinson Beach is a census-designated place in Marin County, California, on the west coast of the United States. Stinson Beach is located east-southeast of
Bolinas, at an elevation of 26 feet (8 m). The population of the Stinson Beach CDP (census-designated place) was 632 at the 2010 census.
</item 89>

<item 90>
WUSH
WUSH is a country music formatted broadcast radio station licensed to Poquoson, Virginia, serving Hampton Roads. WUSH is owned and operated by Sinclair
Telecable, Inc.
</item 90>

<item 91>
Nashville metropolitan area
The Mid-State Nashville - Davidson -- Murfreesboro -- Franklin, TN, Metropolitan Statistical Area Country United States State (s) Tennessee Largest city
Nashville Other cities Murfreesboro, Franklin Area Total 7,484 sq mi (19,380 km) Highest elevation 2,092 ft (638 m) Lowest elevation 359 ft (109 m) Population
(2016 est.) Total 1,865,298 Rank 36th in the U.S. Density 240 / sq mi (106 / km)
</item 91>

<item 92>
Shippingport, Pennsylvania
Shippingport is a borough in Beaver County, Pennsylvania, United States, located along the Ohio River. The population was 214 at the 2010 census.
</item 92>

<item 93>
Devil Hole Run
Devil Hole Run (also known as Devil's Hole Run) is a tributary of Little Fishing Creek in Columbia County, Pennsylvania, in the United States. It is
approximately long and flows through Pine Township. The stream is mostly surrounded by forested land and it is part of a Locally Significant Area listed on the
Columbia County Natural Areas Inventory. It has a single named tributary. Plantlife common in the vicinity of the stream include hemlock trees. Trout inhabit
the stream itself.
</item 93>

<item 94>
Silver Lake (Madison, New Hampshire)
Silver Lake is a water body located in Carroll County in eastern New Hampshire, United States, in the town of Madison. The village of Silver Lake within Madison
lies at the north end of the lake. Water from Silver Lake flows via the West Branch, through the Ossipee Pine Barrens to Ossipee Lake and ultimately to the Saco
River in Maine.
</item 94>

<item 95>
Province of Maryland
The Province of Maryland was an English and later British colony in North America that existed from 1632 until 1776, when it joined the other twelve of the
Thirteen Colonies in rebellion against Great Britain and became the U.S. state of Maryland. Its first settlement and capital was St. Mary's City, in the
southern end of St. Mary's County, which is a peninsula in the Chesapeake Bay and is also bordered by four tidal rivers.
</item 95>

<item 96>
Southampton
The status of the town was changed by a later charter of Charles I by at once the formal separation from Portsmouth and the recognition of Southampton as a
county, In the charter dated 27 June 1640 the formal title of the town became 'The Town and County of the Town of Southampton'. These charters and Royal Grants,
of which there were many, also set out the governance and regulation of the town and port which remained the 'constitution' of the town until the local
government organisation of the later Victorian period which from about 1888 saw the setting up of County Councils across England and Wales and including
Hampshire County Council who now took on some of the function of Government in Southampton Town. In this regime, The Town and County of the Town of Southampton
also became a county borough with shared responsibility for aspects of local government. On 24 February 1964 the status changed again by a Charter of Elizabeth
II, creating the City and County of the City of Southampton.
</item 96>

<item 97>
Somerset Victoria County History
The Somerset Victoria County History is an encyclopaedic history of the county of Somerset in England, forming part of the overall Victoria County History of
England founded in 1899 in honour of Queen Victoria. With ten volumes published in the series A History of the County of Somerset, the Somerset VCH is among the
most substantial of the Victoria County Histories.
</item 97>

<item 98>
Powwow Pond
Powwow Pond is a water body in Rockingham County in southeastern New Hampshire, United States. The outlet of the pond is located in the town of East Kingston,
but most of the lake lies in the town of Kingston. The Powwow River, the outlet of the pond, flows to the Merrimack River in Amesbury, Massachusetts.
</item 98>

<item 99>
David, Kentucky
David is an unincorporated community and coal town in Floyd County, Kentucky, United States along County Route 404. Located in the Appalachian Mountains, it
lies approximately southeast of Lexington. The town was named for David L. Francis, president of Princess Elkhorn Coal Company which originally built and owned
the town. It bears the postal ZIP code 41616. The U.S. Census of 2000 recorded a population of 435.
</item 99>

<item 100>
Lee Vining, California
Lee Vining (formerly, Leevining, Poverty Flat, and Lakeview) is a census-designated place in Mono County, California, United States. It is located
south-southeast of Bridgeport, at an elevation of 6781 feet (2067 m). Lee Vining is located on the southwest shore of Mono Lake. The population was 222 as of
the 2010 census, down from 250 reported as of 2000 by Mono County. At the previous census (1990) the town population was 398, and at the census before that
(1980) it was 315.
</item 100>
=== END ITEM id=bac35614749dbc46 ===

=== ITEM id=fb29e8b36a165cfa ===
Gold sentences and facts:
Sentence 0: Darlings of the Gods is a 1989 Australian mini series about the 1948 trip to Australia by Laurence Olivier and Vivien Leigh and the Old Vic Company, where Olivier and Leigh met Peter Finch.
  Fact 0.0: Darlings of the Gods is a 1989 Australian mini series.
  Fact 0.1: Darlings of the Gods is about the 1948 trip to Australia by Laurence Olivier and Vivien Leigh and the Old Vic Company.
  Fact 0.2: In Darlings of the Gods, Olivier and Leigh met Peter Finch.
Sentence 1: Scarlett O'Hara Scarlett O'Hara as portrayed by Vivien Leigh in the 1939 film adaptation of Gone with the Wind First appearance Gone with the Wind Created by Margaret Mitchell Portrayed by Vivien Leigh (Gone with the Wind) Joanne Whalley (Scarlett) Information Full name Katie Scarlett O'Hara Gender Female Family Gerald O'Hara (father, deceased) Ellen Robillard O'Hara (mother, deceased) Susan Elinor ``Suellen ''O'Hara Benteen (sister) Caroline Irene`` Carreen'' O'Hara (sister) Gerald O'Hara Jr. (name of 3 brothers, all deceased) Spouse (s) Charles Hamilton (1st; deceased) Frank Kennedy (2nd; deceased) Rhett Butler (3rd) Children Wade Hampton Hamilton (son with Charles) Ella Lorena Kennedy (daughter with Frank) Eugenie Victoria ``Bonnie Blue ''Butler (daughter with Rhett; deceased) Katie Colum`` Cat'' Butler (daughter with Rhett in Scarlett) Relatives Langston Butler (father - in - law named in Scarlett; deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen (brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman Catholicism Nationality Confederate, American
  Fact 1.0: Scarlett O'Hara first appeared in Gone with the Wind and was created by Margaret Mitchell.
  Fact 1.1: Vivien Leigh portrayed Scarlett O'Hara in the 1939 film adaptation of Gone with the Wind.
  Fact 1.2: Joanne Whalley portrayed Scarlett O'Hara.
  Fact 1.3: Scarlett O'Hara's full name is Katie Scarlett O'Hara.
  Fact 1.4: Scarlett O'Hara is female, Roman Catholic, and of Confederate, American nationality.
  Fact 1.5: Scarlett O'Hara's father, Gerald O'Hara, is deceased.
  Fact 1.6: Scarlett O'Hara's mother, Ellen Robillard O'Hara, is deceased.
  Fact 1.7: Scarlett O'Hara's sisters are Susan Elinor "Suellen" O'Hara Benteen and Caroline Irene "Carreen" O'Hara.
  Fact 1.8: Scarlett O'Hara has three brothers, all named Gerald O'Hara Jr., and all deceased.
  Fact 1.9: Scarlett O'Hara's first spouse was Charles Hamilton, who is deceased.
  Fact 1.10: Scarlett O'Hara's second spouse was Frank Kennedy, who is deceased.
  Fact 1.11: Scarlett O'Hara's third spouse is Rhett Butler.
  Fact 1.12: Wade Hampton Hamilton is Scarlett O'Hara's son with Charles Hamilton.
  Fact 1.13: Ella Lorena Kennedy is Scarlett O'Hara's daughter with Frank Kennedy.
  Fact 1.14: Eugenie Victoria "Bonnie Blue" Butler is Scarlett O'Hara's daughter with Rhett Butler, and is deceased.
  Fact 1.15: Katie Colum "Cat" Butler is Scarlett O'Hara's daughter with Rhett Butler in Scarlett.
  Fact 1.16: Langston Butler is Scarlett O'Hara's father-in-law named in Scarlett, and is deceased.
  Fact 1.17: Eleanor Butler is Scarlett O'Hara's mother-in-law in the sequel Scarlett.
  Fact 1.18: Ross Butler is Scarlett O'Hara's brother-in-law named in Scarlett.
  Fact 1.19: Rosemary Butler is Scarlett O'Hara's sister-in-law.
  Fact 1.20: Pauline Robillard is Scarlett O'Hara's maternal aunt.
  Fact 1.21: Eulalie Robillard is Scarlett O'Hara's maternal aunt.
  Fact 1.22: Philippe Robillard is a cousin of Scarlett O'Hara's mother.
  Fact 1.23: James O'Hara is Scarlett O'Hara's paternal uncle.
  Fact 1.24: Andrew O'Hara is Scarlett O'Hara's paternal uncle.
  Fact 1.25: Pierre Robillard is Scarlett O'Hara's maternal grandfather.
  Fact 1.26: Solange Prudhomme Robillard is Scarlett O'Hara's maternal grandmother.
  Fact 1.27: Katie Scarlett O'Hara is Scarlett O'Hara's paternal grandmother.
  Fact 1.28: Will Benteen is Scarlett O'Hara's brother-in-law.
  Fact 1.29: An unnamed Benteen is Scarlett O'Hara's niece or nephew, via Suellen and Will.
  Fact 1.30: Melanie Hamilton is Scarlett O'Hara's sister-in-law.
  Fact 1.31: Beau Wilkes is Scarlett O'Hara's nephew.

Retrieved items:
<item 1>
Scarlett O'Hara
Rhett Butler, a wealthy older bachelor and a society pariah, overhears Scarlett express her love to Ashley during a barbecue at Twelve Oaks, the Wilkes' estate.
Rhett admires Scarlett's willfulness and her departure from accepted propriety as well as her beauty. He pursues Scarlett, but is aware of her impetuousness,
childish spite, and her fixation on Ashley. He assists Scarlett in defiance of proper Victorian mourning customs when her husband, Charles Hamilton, dies in a
training camp, and Rhett encourages her hoydenish behavior (by antebellum custom) in Atlanta society. Scarlett, privately chafing from the strict rules of
polite society, finds friendship with Rhett liberating.
</item 1>

<item 2>
Gone with the Wind (film)
Cinematographer Lee Garmes began the production, but on March 11, 1939 -- after a month of shooting footage that Selznick and his associates regarded as ``too
dark ''-- was replaced with Ernest Haller, working with Technicolor cinematographer Ray Rennahan. Garmes completed the first third of the film -- mostly
everything prior to Melanie having the baby -- but did not receive a credit. Most of the filming was done on`` the back forty'' of Selznick International with
all the location scenes being photographed in California, mostly in Los Angeles County or neighboring Ventura County. Tara, the fictional Southern plantation
house, existed only as a plywood and papier - mâché facade built on the Selznick studio lot. For the burning of Atlanta, new false facades were built in front
of the Selznick backlot's many old abandoned sets, and Selznick himself operated the controls for the explosives that burned them down. Sources at the time put
the estimated production costs at $3.85 million, making it the second most expensive film made up to that point, with only Ben - Hur (1925) having cost more.
</item 2>

<item 3>
Ashley Wilkes
Ashley is the man with whom Scarlett O'Hara is obsessed. Gentlemanly yet indecisive, he loves Scarlett, but finds he has more in common with Melanie, his
distant cousin and later his wife. However, he is tormented by his attraction to Scarlett. Unfortunately for him and Scarlett, his failure to deal with his true
feelings for her ruins any chance she has for real happiness with Rhett Butler. Ashley is a complicated character. He is not sympathetic to the cause of the
North. However, he is n't an ardent Confederate patriot, either. What Ashley loves about the South is the serene, peaceful life that he and his dear ones know
at Twelve Oaks and similar plantations. At one point (following the war) he comments to Scarlett that ``had the war not come he would have spent his life
happily buried at Twelve Oaks. ''
</item 3>

<item 4>
Gone with the Wind (film)
Gone with the Wind Theatrical pre-release poster Directed by Victor Fleming Produced by David O. Selznick Screenplay by Sidney Howard Based on Gone with the
Wind by Margaret Mitchell Starring Clark Gable Vivien Leigh Leslie Howard Olivia de Havilland Music by Max Steiner Cinematography Ernest Haller Edited by Hal C.
Kern James E. Newcom Production companies Selznick International Pictures Metro - Goldwyn - Mayer Distributed by Loew's Inc. Release date December 15, 1939
(1939 - 12 - 15) (Atlanta premiere) Running time 221 minutes 234 -- 238 minutes (with overture, intermission, entr'acte, and exit music) Country United States
Language English Budget $3.85 million Box office > $390 million
</item 4>

<item 5>
Vivien Leigh
Vivien Leigh (born Vivian Mary Hartley, and also known as Lady Olivier after 1947; 5 November 1913 -- 8 July 1967) was an English stage and film actress. She
won two Academy Awards for Best Actress for her iconic performances as Scarlett O'Hara in Gone with the Wind (1939) and Blanche DuBois in the film version of A
Streetcar Named Desire (1951), a role she had also played on stage in London's West End in 1949. She also won a Tony Award for her work in the Broadway musical
version of Tovarich (1963).
</item 5>

<item 6>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film, adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and the
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner. It follows her romantic pursuit of
Ashley Wilkes, who is married to his cousin, Melanie Hamilton, and her subsequent marriage to Rhett Butler. The leading roles are played by Vivien Leigh
(Scarlett), Clark Gable (Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 6>

<item 7>
Melanie Hamilton
Melanie Hamilton Wilkes is a fictional character first appearing in the novel "Gone with the Wind" by Margaret Mitchell. In the 1939 film she was portrayed by
Olivia de Havilland. Melanie is Scarlett O'Hara's sister-in-law and eventually her best friend.
</item 7>

<item 8>
Gone with the Wind (film)
Gone with the Wind is a 1939 American epic historical romance film adapted from Margaret Mitchell's 1936 novel of the same name. The film was produced by David
O. Selznick of Selznick International Pictures and directed by Victor Fleming. Set in the American South against the backdrop of the American Civil War and
Reconstruction era, the film tells the story of Scarlett O'Hara, the strong - willed daughter of a Georgia plantation owner, from her romantic pursuit of Ashley
Wilkes, who is married to his cousin, Melanie Hamilton, to her marriage to Rhett Butler. The leading roles are portrayed by Vivien Leigh (Scarlett), Clark Gable
(Rhett), Leslie Howard (Ashley), and Olivia de Havilland (Melanie).
</item 8>

<item 9>
Scarlett O'Hara
Scarlett O'Hara Scarlett O'Hara as portrayed by Vivien Leigh in the 1939 film adaptation of Gone with the Wind First appearance Gone with the Wind Created by
Margaret Mitchell Portrayed by Vivien Leigh (Gone with the Wind) Joanne Whalley (Scarlett) Information Full name Katie Scarlett O'Hara Gender Female Family
Gerald O'Hara (father, deceased) Ellen Robillard O'Hara (mother, deceased) Susan Elinor ``Suellen ''O'Hara Benteen (sister) Caroline Irene`` Carreen'' O'Hara
(sister) Gerald O'Hara Jr. (name of 3 brothers, all deceased) Spouse (s) Charles Hamilton (1st; deceased) Frank Kennedy (2nd; deceased) Rhett Butler (3rd)
Children Wade Hampton Hamilton (son with Charles) Ella Lorena Kennedy (daughter with Frank) Eugenie Victoria ``Bonnie Blue ''Butler (daughter with Rhett;
deceased) Katie Colum`` Cat'' Butler (daughter with Rhett in Scarlett) Relatives Langston Butler (father - in - law named in Scarlett;
</item 9>

<item 10>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 10>
=== END ITEM id=fb29e8b36a165cfa ===
