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

=== ITEM id=bbd4aad1770576d1 ===
Gold sentences and facts:
Sentence 0: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 0.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 0.1: Minneapolis lies just north of the confluence of the Mississippi River and the Minnesota River.
  Fact 0.2: Minneapolis adjoins Saint Paul.
  Fact 0.3: Saint Paul is the state's capital.
  Fact 0.4: Minneapolis is abundantly rich in water.
  Fact 0.5: Minneapolis has 13 lakes.
  Fact 0.6: Minneapolis has wetlands.
  Fact 0.7: Minneapolis has the Mississippi River among its water features.
  Fact 0.8: Minneapolis has creeks and waterfalls.
  Fact 0.9: Minneapolis's water features are connected by parkways in the Chain of Lakes.
  Fact 0.10: Minneapolis's water features are connected by parkways in the Grand Rounds National Scenic Byway.
  Fact 0.11: Minneapolis was once the world's flour milling capital.
  Fact 0.12: Minneapolis was once a hub for timber.
  Fact 0.13: The city of Minneapolis and its surrounding region are the primary business center between Chicago and Seattle.
  Fact 0.14: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 0.15: The Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 0.16: Minneapolis is an integral link to the global economy.
  Fact 0.17: Minneapolis is categorized as a global city.
Sentence 1: Write This Down is an American Christian rock band from Minneapolis, Minnesota. Formed in 2005, the band consists of vocalists and guitarists Nate Rockwell and Mike Kuwica, bassist Nick Lombardo and drummer Chad Nichols. Their music has been featured on Internet-based radio stations, receiving regular rotation on RadioU and ChristianRock.Net. On May 10, 2010, their album, "Write This Down", peaked at No. 45 on "Billboard's" Christian Albums chart.
  Fact 1.0: Write This Down is an American Christian rock band.
  Fact 1.1: Write This Down is from Minneapolis, Minnesota.
  Fact 1.2: Write This Down was formed in 2005.
  Fact 1.3: Write This Down consists of vocalists and guitarists Nate Rockwell and Mike Kuwica.
  Fact 1.4: Write This Down consists of bassist Nick Lombardo.
  Fact 1.5: Write This Down consists of drummer Chad Nichols.
  Fact 1.6: Write This Down's music has been featured on Internet-based radio stations.
  Fact 1.7: Write This Down's music has received regular rotation on RadioU.
  Fact 1.8: Write This Down's music has received regular rotation on ChristianRock.Net.
  Fact 1.9: On May 10, 2010, Write This Down's album 'Write This Down' peaked at No. 45 on Billboard's Christian Albums chart.
Sentence 2: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 2.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 2.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 2.2: The Mississippi River flows entirely in the United States.
  Fact 2.3: The Mississippi River's drainage basin reaches into Canada.
  Fact 2.4: The Mississippi River rises in northern Minnesota.
  Fact 2.5: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico.
  Fact 2.6: The Mississippi's watershed drains all or parts of 31 U.S. states.
  Fact 2.7: The Mississippi's watershed drains all or parts of 2 Canadian provinces.
  Fact 2.8: The Mississippi's watershed lies between the Rocky and Appalachian Mountains.
  Fact 2.9: The Mississippi River ranks as the fourth-longest river in the world.
  Fact 2.10: The Mississippi River ranks as the fifteenth-largest river in the world by discharge.
  Fact 2.11: The Mississippi River borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.

Retrieved items:
<item 1>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 1>

<item 2>
Saint-Maurice River
The Saint-Maurice River (Atikamekw: "Tapiskwan sipi") flows North to South in central Quebec from Gouin Reservoir to empty into the Saint Lawrence River at
Trois-Rivières, in the province of Quebec, in Canada. From its source at Gouin Reservoir, located at the same latitude as the Lac Saint-Jean, the river has a
total drop of about 405 meters, to finally reach the St. Lawrence river at Trois-Rivières. The river is 563 km in length and has a drainage basin of 43,300 km²
(16,700 sq.miles). Saint-Maurice river is one of the most important tributaries of the St. Lawrence river.
</item 2>

<item 3>
Dark Run
Dark Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through Union Township.
The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class D Wild Trout Waters. Eight species of
fish inhabit the stream. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the main soil is the Leck Kill soil. The stream
has several unnamed tributaries.
</item 3>

<item 4>
Ekulu River
The River Ekulu is a long river and the largest body of water in the city of Enugu in Enugu State, southeastern Nigeria, and it originates in the same city as
well.
</item 4>

<item 5>
Portage Diversion
The Portage Diversion () (also known as the Assiniboine River Floodway) is a water control structure on the Assiniboine River near Portage la Prairie, Manitoba,
Canada. The project was made as part of a larger attempt to prevent flooding in the Red River Valley. The Portage Diversion consists of two separate gates which
divert some of the flow of water in the Assiniboine River to a 29 km long diversion channel that empties into Lake Manitoba near Delta Beach. This helps prevent
flooding on the Assiniboine down river from the diversion, including in Winnipeg, where the Assiniboine River meets the Red River.
</item 5>

<item 6>
Beaver Dam, Wisconsin
Beaver Dam is a city in Dodge County, Wisconsin, United States, along Beaver Dam Lake and the Beaver Dam River. The estimated population was 16,564 in 2016,
making it the largest city primarily located in Dodge County. It is the principal city of the Beaver Dam Micropolitan Statistical area. The city is adjacent to
the Town of Beaver Dam.
</item 6>

<item 7>
New York City
New York City is supplied with drinking water by the protected Catskill Mountains watershed. As a result of the watershed's integrity and undisturbed natural
water filtration system, New York is one of only four major cities in the United States the majority of whose drinking water is pure enough not to require
purification by water treatment plants. The Croton Watershed north of the city is undergoing construction of a US$3.2 billion water purification plant to
augment New York City's water supply by an estimated 290 million gallons daily, representing a greater than 20% addition to the city's current availability of
water. The ongoing expansion of New York City Water Tunnel No. 3, an integral part of the New York City water supply system, is the largest capital construction
project in the city's history.
</item 7>

<item 8>
Dow City, Iowa
Dow City is a city in Crawford County, Iowa, United States, along the Boyer River. The population was 510 at the 2010 census.
</item 8>

<item 9>
Nile
The Nile (Arabic: النيل‎, written as al-Nīl; pronounced as an-Nīl) is a major north-flowing river in northeastern Africa, and is the longest river in Africa and
the disputed longest river in the world (Brazilian government claims that the Amazon River is longer than the Nile). The Nile, which is about 6,650 km (4,130
mi) long, is an "international" river as its drainage basin covers eleven countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the
Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.The river
Nile has two major tributaries, the White Nile and Blue Nile. The White Nile is considered to be the headwaters and primary stream of the Nile itself. The Blue
Nile, however, is the source of most of the water and silt. The White Nile is longer and rises in the Great Lakes region of central Africa, with the most
distant source still undetermined but located in either Rwanda or Burundi.
</item 9>

<item 10>
Black Creek (Toronto)
Black Creek is a river in the Golden Horseshoe region of Ontario, Canada. It flows from the city of Vaughan in Regional Municipality of York to the Humber River
in Toronto. Black Creek is smaller than most of the waterways in the Greater Toronto Area.
</item 10>

<item 11>
Delaware Route 404
Delaware Route 404 (DE 404) is a major state highway in Sussex County, Delaware that spans the width of the state. DE 404's western terminus is at the Maryland
border northwest of Bridgeville, where it continues as Maryland Route 404 (MD 404), and its eastern terminus is at the Five Points intersection with U.S. Route
9 (US 9), DE 1, and US 9 Business (US 9 Bus.). The route passes through rural areas as well as the towns of Bridgeville and Georgetown. DE 404 runs concurrent
with DE 18 from east of Bridgeville to Georgetown and with US 9 from Georgetown to Five Points. DE 404 has a business route, DE 404 Bus., that passes through
Bridgeville and a truck route, DE 404 Truck, that bypasses Georgetown. DE 404, along with MD 404, serves as a major route connecting the Chesapeake Bay Bridge
and the Baltimore-Washington Metropolitan Area with the Delaware Beaches.
</item 11>

<item 12>
West Branch Run
West Branch Run (also known as West Branch Little Fishing Creek ) is a tributary of Little Fishing Creek in Lycoming County and Columbia County, in
Pennsylvania, in the United States. It is approximately long and flows through Jordan Township, Lycoming County and . The area of the stream's watershed is .
The stream's only named tributary is Shingle Run. West Branch Run flows through a valley known as California Hollow, which is listed as a "locally significant
site" on the Columbia County Natural Areas Inventory. The Shoemaker Covered Bridge also crosses the stream, as does at least one other bridge in Lycoming
County.
</item 12>

<item 13>
Swampy Plain River
Swampy Plain River (and in some places Swampy Plains River), a perennial stream that is part of the Murray catchment within the Murray–Darling basin, is located
in the Snowy Mountains bioregion of New South Wales, Australia.
</item 13>

<item 14>
Downing Park (Newburgh, New York)
Downing Park is the largest of several public parks in the city of Newburgh, New York, United States. The park was designed in the late 19th century by
Frederick Law Olmsted and Calvert Vaux, who gave the design to the city on the condition it would be named after their mentor, Andrew Jackson Downing, a
Newburgh native who had died in a steamboat accident on the Hudson River in 1852.
</item 14>

<item 15>
Frozen Run
Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township.
The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of
the watershed are impaired due to siltation. The stream has several unnamed tributaries.
</item 15>

<item 16>
Reconquista River
The Reconquista River (Spanish, Río Reconquista) is a small river in the province of Buenos Aires, Argentina. Together with the Riachuelo, it is one of the most
contaminated watercourses in the country.
</item 16>

<item 17>
Crooked Run (Catawissa Creek tributary)
Crooked Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North Union
Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. However,
it is impaired by atmospheric deposition. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pocono Formation and the main
soils are the Leck Kill soil and the Hazleton soil.
</item 17>

<item 18>
Tijuana River
The Arroyo de las Palmas, the main tributary of the Tijuana River, flows out of the mountains to the east into the reservoir behind the Abelardo L. Rodríguez
Dam. Downstream from the Rodríguez Dam, water flows through Tijuana in a concrete channel to the international border; there it continues west through the
Tijuana River Valley for a distance of about nine miles to the estuary and then to the Pacific Ocean.
</item 18>

<item 19>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 19>

<item 20>
Potomac River
The Potomac River (/ pəˈtoʊmək / (listen)) is located along the mid-Atlantic Ocean coast of the United States and flows into the Chesapeake Bay. The river (main
stem and North Branch) is approximately 405 miles (652 km) long, with a drainage area of about 14,700 square miles (38,000 km). In terms of area, this makes the
Potomac River the fourth largest river along the Atlantic coast of the United States and the 21st largest in the United States. Over 5 million people live
within the Potomac watershed.
</item 20>

<item 21>
Clearwater River (Quebec)
The Clearwater River (in French: Rivière à l'Eau Claire) is a river flowing on the east shore of Lake Guillaume-Delisle (formerly designated "Richmond Gulf"),
which empties into the Hudson Bay. The "Clearwater River" is located in Nunavik, in the west of the Labrador peninsula, in the administrative region of
Nord-du-Québec, in Quebec, in Canada. This river drains Clearwater Lake into Lac Guillaume-Delisle.
</item 21>

<item 22>
Allegheny River
The Allegheny River (/ ˌæləˈɡeɪni / AL - ə - GAY - nee) is a principal tributary of the Ohio River; it is located in the Eastern United States. The Allegheny
River joins with the Monongahela River to form the Ohio River at the ``Point ''of Point State Park in Downtown Pittsburgh, Pennsylvania. The Allegheny River is,
by volume, the main headstream of the Ohio River.
</item 22>

<item 23>
Mzingwane River
The Mzingwane River, formerly known Umzingwane River as or Umzingwani River is a major left-bank tributary of the Limpopo River in Zimbabwe. It rises near Fort
Usher, Matobo District, south of Bulawayo and flows into the Limpopo River near Beitbridge, downstream of the mouth of the Shashe River and upstream of the
mouth of the Bubye River.
</item 23>

<item 24>
Darling Mills Creek
The Darling Mills Creek, an urban watercourse that is part of the Parramatta River catchment, is located in Greater Western Sydney, New South Wales, Australia.
</item 24>

<item 25>
Mississippi River
The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system.
Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320
miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S.
states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the
world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas,
Mississippi, and Louisiana.
</item 25>

<item 26>
Oklahoma City
The city is roughly bisected by the North Canadian River (recently renamed the Oklahoma River inside city limits). The North Canadian once had sufficient flow
to flood every year, wreaking destruction on surrounding areas, including the central business district and the original Oklahoma City Zoo. In the 1940s, a dam
was built on the river to manage the flood control and reduced its level. In the 1990s, as part of the citywide revitalization project known as MAPS, the city
built a series of low-water dams, returning water to the portion of the river flowing near downtown. The city has three large lakes: Lake Hefner and Lake
Overholser, in the northwestern quarter of the city; and the largest, Lake Stanley Draper, in the sparsely populated far southeast portion of the city.
</item 26>

<item 27>
Rhine
The Rhine is the longest river in Germany. It is here that the Rhine encounters some more of its main tributaries, such as the Neckar, the Main and, later, the
Moselle, which contributes an average discharge of more than 300 m3/s (11,000 cu ft/s). Northeastern France drains to the Rhine via the Moselle; smaller rivers
drain the Vosges and Jura Mountains uplands. Most of Luxembourg and a very small part of Belgium also drain to the Rhine via the Moselle. As it approaches the
Dutch border, the Rhine has an annual mean discharge of 2,290 m3/s (81,000 cu ft/s) and an average width of 400 m (1,300 ft).
</item 27>

<item 28>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 28>

<item 29>
Shannon Brook
The Shannon Brook, a perennial stream of the Richmond River catchment, is located in Northern Rivers region in the state of New South Wales, Australia.
</item 29>

<item 30>
Found Drowned
Found Drowned is an oil painting by George Frederic Watts, c. 1850, inspired by Thomas Hood's 1844 poem "The Bridge of Sighs".
</item 30>

<item 31>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is long, and its largest tributary is the Snake River. Its drainage basin is roughly the size of France and extends
into seven US states and a Canadian province. The fourth-largest river in the United States by volume, the Columbia has the greatest flow of any North American
river entering the Pacific.
</item 31>

<item 32>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 32>

<item 33>
WRVF
WRVF (101.5 FM, "101.5 The River") is an American adult contemporary music formatted radio station in Toledo, Ohio, owned by iHeartMedia, Inc. (formerly Clear
Channel Communications). The station boasts a signal that covers most of northwestern Ohio and southeastern Michigan and can be heard well in parts of the
Detroit area. The station is audible as far north as Sterling Heights, Michigan, as far east as Sandusky, Ohio, westward almost to the Indiana state line, and
almost as far south as Lima, Ohio. The 101.5 frequency has featured some form of soft music format for decades, evolving from easy listening into mainstream AC.
</item 33>

<item 34>
Defot Creek
Defot Creek is a creek located in the Stikine Region of British Columbia. The creek is a tributary of the west fork of the Canyon River. Defot Creek is located
north west of Dease Lake. The creek came to prominence when John Defot discovered gold there in 1878. Two hundred miners moved into the region and created a
camp called Defot. Defot was mined using wing damming and sluicing. By 1880 fewer than 40 miners remained at the creek as the gold supply dwindled.
</item 34>

<item 35>
Trevi Fountain
The Trevi Fountain () is a fountain in the Trevi district in Rome, Italy, designed by Italian architect Nicola Salvi and completed by Giuseppe Pannini and
several others. Standing high and wide, it is the largest Baroque fountain in the city and the most famous fountain in the world. The fountain has appeared in
several notable films, including "Roman Holiday", Federico Fellini's "La Dolce Vita", the eponymous "Three Coins in the Fountain", "The Lizzie McGuire Movie",
and "Sabrina Goes to Rome".
</item 35>

<item 36>
Elliott Bay
Elliott Bay is a part of the Central Basin region of Puget Sound in the U.S. state of Washington that extends southeastward between West Point in the north and
Alki Point in the south. Seattle was founded on this body of water in the 1850s and has since grown to encompass it completely. The waterway it provides to the
Pacific Ocean has served as a key element of the city's economy, enabling the Port of Seattle to become one of the busiest ports in the United States.
</item 36>

<item 37>
Mud Run (Green Creek tributary)
Mud Run is a tributary of Green Creek in Columbia County, Pennsylvania, in the United States. It is long and flows through Greenwood Township. The stream's
watershed has an area of 13.3 square miles and is located in Greenwood Township, Orange Township, and Mount Pleasant Township. The stream is in the ridge and
valley physiographic province. Its annual load of sediment is . The Kramer Covered Bridge crosses the stream.
</item 37>

<item 38>
Richmond, Virginia
Richmond's original street grid, laid out in 1737, included the area between what are now Broad, 17th, and 25th Streets and the James River. Modern Downtown
Richmond is located slightly farther west, on the slopes of Shockoe Hill. Nearby neighborhoods include Shockoe Bottom, the historically significant and
low-lying area between Shockoe Hill and Church Hill, and Monroe Ward, which contains the Jefferson Hotel. Richmond's East End includes neighborhoods like
rapidly gentrifying Church Hill, home to St. John's Church, as well as poorer areas like Fulton, Union Hill, and Fairmont, and public housing projects like
Mosby Court, Whitcomb Court, Fairfield Court, and Creighton Court closer to Interstate 64.
</item 38>

<item 39>
List of tributaries of Catawissa Creek
Catawissa Creek is a long creek flowing into the Susquehanna River with 26 named tributaries, of which 19 are direct tributaries. The creek flows through
Luzerne, Schuylkill, and Columbia counties in Pennsylvania. The two shortest tributaries are approximately long, while the longest is about in length. The
tributaries include seventeen runs, six creeks, and three hollows (unnamed streams named after named valleys that they flow through). By length, the five
largest tributaries of Catawissa Creek are Little Catawissa Creek, Tomhicken Creek, Scotch Run, Beaver Run, and Messers Run. By watershed area, the five largest
tributaries are Tomhicken Creek, Little Catawissa Creek, Beaver Run, Scotch Run, and Messers Run.
</item 39>

<item 40>
Blaxland Creek
Blaxland Creek rises in the western suburbs of Sydney, about east south-east of and flows generally north by east, and then north-east by east before reaching
its confluence with South Creek, in the suburb of . The creek has a course of approximately .
</item 40>

<item 41>
Chaffey Dam
Chaffey Dam is a minor ungated rock fill with clay core embankment dam with an uncontrolled "morning glory" spillway across the Peel River, located upstream of
the city of Tamworth, in the New England region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply, and water
conservation.
</item 41>

<item 42>
Kensington Canal
The Kensington Canal was a canal, about two miles long, opened in 1828 in London from the River Thames on the parish boundary between Chelsea and Fulham, along
the line of Counter's Creek, to a basin near Warwick Road in Kensington. It had one lock near the Kensington Basin and wharves on the Fulham side, south of
Lillie bridge. It was not commercially successful, and was purchased by a railway company, which laid a line along the route of the canal on the Fulham side. A
second railway line followed in the filled-in littoral of the canal, thus one became London Underground's Wimbledon branch and the other, the West London Line.
</item 42>

<item 43>
Mexico City
The city grew as the population did, coming up against the lake's waters. As the depth of the lake water fluctuated, Mexico City was subject to periodic
flooding. A major labor draft, the desagüe, compelled thousands of Indians over the colonial period to work on infrastructure to prevent flooding. Floods were
not only an inconvenience but also a health hazard, since during flood periods human waste polluted the city's streets. By draining the area, the mosquito
population dropped as did the frequency of the diseases they spread. However, draining the wetlands also changed the habitat for fish and birds and the areas
accessible for Indian cultivation close to the capital.
</item 43>

<item 44>
Plymouth
Plymouth lies between the River Plym to the east and the River Tamar to the west; both rivers flow into the natural harbour of Plymouth Sound. Since 1967, the
unitary authority of Plymouth has included the, once independent, towns of Plympton and Plymstock which lie along the east of the River Plym. The River Tamar
forms the county boundary between Devon and Cornwall and its estuary forms the Hamoaze on which is sited Devonport Dockyard.
</item 44>

<item 45>
Wassaw Sound
Wassaw Sound is a bay of the Atlantic Ocean on the coast of Georgia, United States near Savannah at the mouth of the Wilmington River.
</item 45>

<item 46>
Nanjing
Nanjing, with a total land area of 6,598 square kilometres (2,548 sq mi), is situated in the heartland of drainage area of lower reaches of Yangtze River, and
in Yangtze River Delta, one of the largest economic zones of China. The Yangtze River flows past the west side and then north side of Nanjing City, while the
Ningzheng Ridge surrounds the north, east and south side of the city. The city is 300 kilometres (190 mi) west-northwest of Shanghai, 1,200 kilometres (750 mi)
south-southeast of Beijing, and 1,400 kilometres (870 mi) east-northeast of Chongqing. The downstream Yangtze River flows from Jiujiang, Jiangxi, through Anhui
and Jiangsu to East Sea, north to drainage basin of downstream Yangtze is Huai River basin and south to it is Zhe River basin, and they are connected by the
Grand Canal east to Nanjing.
</item 46>

<item 47>
Staaten River
The river rises of the western slopes of the Great Dividing Range approximately west of Cairns. The river flows generally northwest to the Staaten River
National Park and then west, joined by eleven minor tributaries before reaching its mouth and emptying into the Gulf of Carpentaria. From source to mouth the
river's waters overflow into intertwining lagoons that create an enormous wetland sanctuary for a vast array of unique wildlife and plants. When the rains of
the wet season cease, the Staaten River retreats from the floodplains and wetlands and becomes little more than a thread trickling down wide sand banks and a
string of important lagoon refuges. The river descends over its course.
</item 47>

<item 48>
Lake Ontario
Lake Ontario is one of the five Great Lakes of North America. It is surrounded on the north, west, and southwest by the Canadian province of Ontario, and on the
south and east by the American state of New York, whose water boundaries meet in the middle of the lake. Ontario, Canada's most populous province, was named for
the lake. Many of Ontario's most populous cities, including Toronto, Canada's most populous city, and Hamilton, are on the lake's northern or western shores. In
the Huron language, the name Ontarí'io means "Lake of Shining Waters". Its primary inlet is the Niagara River from Lake Erie.  The last in the Great Lakes
chain, Lake Ontario serves as the outlet to the Atlantic Ocean via the Saint Lawrence River. It is the only Great Lake not to border the state of Michigan.
</item 48>

<item 49>
Parramatta River
The Parramatta River is an intermediate tide dominated, drowned valley estuary located in Sydney, New South Wales, Australia. With an average depth of , the
Parramatta River is the main tributary of Sydney Harbour, a branch of Port Jackson. Secondary tributaries include the smaller Lane Cove and Duck rivers.
</item 49>

<item 50>
Promises Written in Water
Promises Written in Water is a 2010 drama film written, directed, edited, and produced by Vincent Gallo. The cast includes Vincent Gallo, Delfine Bafort, Sage
Stallone, Lisa Love and Hope Tomaselli.
</item 50>

<item 51>
Lansdowne River
Lansdowne River, a watercourse of the Manning River catchment, is located in the Mid North Coast district of New South Wales, Australia.
</item 51>

<item 52>
Cabramatta Creek
Cabramatta Creek, an urban watercourse of the Georges River catchment, is located in the south-western region of Sydney, in New South Wales, Australia.
</item 52>

<item 53>
Willamette River
The Willamette River ( ) is a major tributary of the Columbia River, accounting for 12 to 15 percent of the Columbia's flow. The Willamette's main stem is long,
lying entirely in northwestern Oregon in the United States. Flowing northward between the Oregon Coast Range and the Cascade Range, the river and its
tributaries form the Willamette Valley, a basin that contains two-thirds of Oregon's population, including the state capital, Salem, and the state's largest
city, Portland, which surrounds the Willamette's mouth at the Columbia.
</item 53>

<item 54>
Ohio River
The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its
length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the
Mississippi River at the city of Cairo, Illinois.
</item 54>

<item 55>
Fire and Water (sculpture)
Fire and Water is a public art work by American artist John Luttropp, located on the southwest side of Milwaukee, Wisconsin. The multi-element architectural
sculpture was created for the entrance of the Milwaukee Fire Department Engine Company #25 station. It is located at 300 S. 84th St.
</item 55>

<item 56>
Wallagaraugh River
The Wallagaraugh River is a perennial river of the Genoa River catchment, with its headwaters located in the South Coast region of New South Wales and its lower
reaches located in the East Gippsland region of Victoria, Australia.
</item 56>

<item 57>
George W. Childs Recreation Site
The George W. Childs Recreation Site is a former Pennsylvania state park that is the site of a number of cascade waterfalls along Dingmans Creek; it has been
part of the Delaware Water Gap National Recreation Area since 1983. It is located in Dingmans Ferry in Delaware Township, Pike County, Pennsylvania and is named
for the late newspaper publisher George William Childs, whose widow deeded the land to the Commonwealth of Pennsylvania in 1912. The site contains three main
waterfalls: Factory Falls, Fulmer Falls and Deer Leap Falls and is a few miles upstream from Dingmans Falls and Silverthread Falls.
</item 57>

<item 58>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 58>

<item 59>
Swannanoa River
The Swannanoa River flows through the Swannanoa Valley of western North Carolina, and is a major tributary to the French Broad River. It begins at its
headwaters in Black Mountain, NC, however, it also has a major tributary near its headwaters: Flat Creek, which begins on the slopes of Mount Mitchell. The
Swannanoa River ends when it meets the French Broad at Biltmore Estate in Asheville. The river is 22 miles or 35 kilometers long, and it flows entirely within
the geographical boundaries of Buncombe County. It is a valuable resource to the county, providing drinking water to the Asheville metropolitan area, and
numerous recreational opportunities. In September 2004, massive rains from the remnants of Hurricane Frances and Hurricane Ivan caused the Swannanoa to flood,
causing major damage to the Biltmore Village section of Asheville, and to the other communities that it flows through.
</item 59>

<item 60>
Montana
Montana contains thousands of named rivers and creeks, 450 miles (720 km) of which are known for "blue-ribbon" trout fishing. Montana's water resources provide
for recreation, hydropower, crop and forage irrigation, mining, and water for human consumption. Montana is one of few geographic areas in the world whose
rivers form parts of three major watersheds (i.e. where two continental divides intersect). Its rivers feed the Pacific Ocean, the Gulf of Mexico, and Hudson
Bay. The watersheds divide at Triple Divide Peak in Glacier National Park.
</item 60>

<item 61>
Wolli Creek
Wolli Creek () is an urban watercourse of the Cooks River catchment located in the southern suburbs of Sydney, in New South Wales, Australia.
</item 61>

<item 62>
Niagara Falls
The peak flow over Horseshoe Falls was recorded at 225,000 cubic feet (6,400 m) per second. The average annual flow rate is 85,000 cubic feet (2,400 m) per
second. Since the flow is a direct function of the Lake Erie water elevation, it typically peaks in late spring or early summer. During the summer months, at
least 100,000 cubic feet (2,800 m) per second of water traverses the falls, some 90% of which goes over the Horseshoe Falls, while the balance is diverted to
hydroelectric facilities. This is accomplished by employing a weir -- the International Control Dam -- with movable gates upstream from the Horseshoe Falls. The
falls' flow is further halved at night, and, during the low tourist season in the winter, remains a minimum of 50,000 cubic feet (1,400 m) per second. Water
diversion is regulated by the 1950 Niagara Treaty and is administered by the International Niagara Board of Control (IJC).
</item 62>

<item 63>
Wangat River
Wangat River, a perennial river of the Hunter River catchment, is located in the Hunter region of New South Wales, Australia.
</item 63>

<item 64>
Boomi River
The Boomi River, an anabranch of the Barwon River and part of the Macintyre catchment within the Murray–Darling basin, is located in the north–western slopes
region of New South Wales, flowing downstream into the South Downs region of Queensland, Australia.
</item 64>

<item 65>
Little Crooked Run
Little Crooked Run is a tributary of Tomhicken Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North
Union Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. The
main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pottsville Formation and the main soil is the Hazleton soil.
</item 65>

<item 66>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 66>

<item 67>
Corus Quay
Corus Quay, originally named First Waterfront Place, is an eight-storey commercial office tower located on a waterfront site in Toronto, Ontario, Canada. The
building is the first major development planned for the East Bayfront district, and completed construction at the foot of Jarvis Street. Corus Quay is Corus
Entertainment's new Toronto headquarters, consolidating its 10 locations and 1,200 employees into one site. The building was being developed by the Toronto
Economic Development Corporation (TEDCO), a city agency. Funding for the project came from TEDCO's equity, city loans and a million contribution from the city
contributed via Waterfront Toronto.
</item 67>

<item 68>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 68>

<item 69>
Cup and Saucer Creek
Cup and Saucer Creek, an urban watercourse of the Cooks River catchment, is located in the Canterbury-Bankstown region of Sydney, in New South Wales, Australia.
</item 69>

<item 70>
Write This Down (band)
Write This Down is an American Christian rock band from Minneapolis, Minnesota. Formed in 2005, the band consists of vocalists and guitarists Nate Rockwell and
Mike Kuwica, bassist Nick Lombardo and drummer Chad Nichols. Their music has been featured on Internet-based radio stations, receiving regular rotation on
RadioU and ChristianRock.Net. On May 10, 2010, their album, "Write This Down", peaked at No. 45 on "Billboard's" Christian Albums chart.
</item 70>

<item 71>
Wysox Creek
Wysox Creek is a tributary of the Susquehanna River in Bradford County, Pennsylvania, in the United States. It is approximately long and flows through Windham
Township, Orwell Township, Rome Township, and Wysox Township. It is possible to canoe on part of the creek's length.
</item 71>

<item 72>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is 1,243 miles (2,000 km) long, and its largest tributary is the Snake River. Its drainage basin is roughly the size
of France and extends into seven US states and a Canadian province. The fourth - largest river in the United States by volume, the Columbia has the greatest
flow of any North American river entering the Pacific.
</item 72>

<item 73>
Thames Ditton
Thames Ditton is a suburban village by and on the River Thames, in the Elmbridge borough of Surrey, England. Apart from a large inhabited island in the river,
it lies on the southern bank, centred 12.2 miles (19.6 km) southwest of Charing Cross in central London. Thames Ditton is just outside Greater London but within
the Greater London Urban Area as defined by the Office for National Statistics. Its clustered village centre and shopping area on a winding High Street is
surrounded by housing, schools and sports areas. Its riverside faces the Thames Path and Hampton Court Palace Gardens and golf course in the London Borough of
Richmond upon Thames. Its most commercial area is spread throughout its conservation area and contains restaurants, cafés, shops and businesses.
</item 73>

<item 74>
Ngaruroro River
The Ngaruroro is one of several rivers that helped form the alluvial Heretaunga Plains at the south end of the coast of Hawke Bay. The course of the Ngaruroro
has changed several times, originally flowing down what is now the Clive River. It changed to much of its present course in 1867 during a major flood. In 1969,
the bottom 4 km of river was diverted more directly to the coast (near Pakowhai Road) in an effort to reduce flooding. The Karamu and Clive remain as rivers,
but drain a smaller catchment.
</item 74>

<item 75>
New York City
New York City is located on one of the world's largest natural harbors, and the boroughs of Manhattan and Staten Island are (primarily) coterminous with islands
of the same names, while Queens and Brooklyn are located at the west end of the larger Long Island, and The Bronx is located at the southern tip of New York
State's mainland. This situation of boroughs separated by water led to the development of an extensive infrastructure of bridges and tunnels. Nearly all of the
city's major bridges and tunnels are notable, and several have broken or set records.
</item 75>

<item 76>
Oxyrhynchus
For more than 1000 years, the inhabitants of Bahnasa dumped garbage at a series of sites out in the desert sands beyond the town limits. The fact that the town
was built on a canal rather than on the Nile itself was important, because this meant that the area did not flood every year with the rising of the river, as
did the districts along the riverbank. When the canals dried up, the water table fell and never rose again. The area west of the Nile has virtually no rain, so
the garbage dumps of Oxyrhynchus were gradually covered with sand and were forgotten for another 1000 years.
</item 76>

<item 77>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 77>

<item 78>
Mississippi River
The Mississippi River has the world's fourth - largest drainage basin (``watershed ''or`` catchment''). The basin covers more than 1,245,000 square miles
(3,220,000 km), including all or parts of 31 U.S. states and two Canadian provinces. The drainage basin empties into the Gulf of Mexico, part of the Atlantic
Ocean. The total catchment of the Mississippi River covers nearly 40% of the landmass of the continental United States. The highest point within the watershed
is also the highest point of the Rocky Mountains, Mount Elbert at 14,440 feet (4,400 m).
</item 78>

<item 79>
Water supply and sanitation in South Africa
Total annual water withdrawal was estimated at 12.5 km3 in 2000, of which about 17% was for municipal water use. In the northern parts of the country, both
surface water and groundwater resources are nearly fully developed and utilised. In the well - watered southeastern regions of the country significant
undeveloped and little - used resources exist. The Gauteng area around Johannesburg, which is very water scarce, receives water from various dams in the area
such as the Vaal Dam and imports water from the Orange River system through the Lesotho Highlands Water Project, in particular from the Katse Dam. Cape Town
receives its drinking water from an extensive system of rivers and dams, including the Berg River Dam.
</item 79>

<item 80>
Maria River (Australia)
Maria River, a watercourse of the Hastings River catchment, is located in the Mid North Coast region of New South Wales, Australia.
</item 80>

<item 81>
Mummel River
Mummel River, a watercourse of the Manning River catchment, is located in the Northern Tablelands and Mid North Coast districts of New South Wales, Australia.
</item 81>

<item 82>
Winyah Bay
Winyah Bay is a coastal estuary that is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River in Georgetown County, in
eastern South Carolina. Its name comes from the Winyaw, who used to inhabit the region during the eighteenth century. The historic port city of Georgetown is
located on the bay, and the bay generally serves as the terminating point for the Grand Strand.
</item 82>

<item 83>
Bardwell Creek
Bardwell Creek, an urban watercourse of the Cooks River catchment, is located in the southern suburbs of Sydney, in New South Wales, Australia.
</item 83>

<item 84>
Mamaroneck River
The Mamaroneck River is a freshwater stream located in Southern Westchester County, New York. The river forms in White Plains and Harrison and flows south
through Mamaroneck Town and Village, where it empties into Mamaroneck Harbor and Long Island Sound. The name of the river comes from a local native American
word meaning, "where the fresh water meets the salt water." The river flows into Long Island Sound.
</item 84>

<item 85>
Wallingat River
Wallingat River, a watercourse of the Mid-Coast Council system, is located in the Mid North Coast district of New South Wales, Australia.
</item 85>

<item 86>
Cumberland River
Although the Cumberland River basin is predominantly rural, there are also some large cities on the river, including Nashville and Clarksville, both in
Tennessee. In addition, the river system has been extensively developed for flood control, with major dams impounding both the main stem and many of its
important tributaries.
</item 86>

<item 87>
Philadelphia
Historically, Philadelphia sourced its water by the Fairmount Water Works, the nation's first major urban water supply system. In 1909, Water Works was
decommissioned as the city transitioned to modern sand filtration methods. Today, the Philadelphia Water Department (PWD) provides drinking water, wastewater
collection, and stormwater services for Philadelphia, as well as surrounding counties. PWD draws about 57 percent of its drinking water from the Delaware River
and the balance from the Schuylkill River. The public wastewater system consists of three water pollution control plants, 21 pumping stations, and about 3,657
miles of sewers. A 2007 investigation by the Environmental Protection Agency found elevated levels of Iodine-131 in the city's potable water.[citation needed]
In 2012, the EPA's readings discovered that the city had the highest readings of I-131 in the nation. The city campaigned against an Associated Press report
that the high levels of I-131 were the results of local gas drilling in the Upper Delaware River.[citation needed]
</item 87>

<item 88>
Little River (Wingecarribee)
The Little River, a watercourse that is part of the Hawkesbury-Nepean catchment, is located in the Southern Highlands region of New South Wales, Australia.
</item 88>

<item 89>
Toongabbie Creek
Toongabbie Creek, an urban watercourse that is part of the Parramatta River catchment, is located in Greater Western Sydney, New South Wales, Australia.
</item 89>

<item 90>
Southampton
The River Test runs along the western border of the city, separating it from the New Forest. There are bridges over the Test from Southampton, including the
road and rail bridges at Redbridge in the south and the M27 motorway to the north. The River Itchen runs through the middle of the city and is bridged in
several places. The northernmost bridge, and the first to be built, is at Mansbridge, where the A27 road crosses the Itchen. The original bridge is closed to
road traffic, but is still standing and open to pedestrians and cyclists. The river is bridged again at Swaythling, where Woodmill Bridge separates the tidal
and non tidal sections of the river. Further south is Cobden Bridge which is notable as it was opened as a free bridge (it was originally named the Cobden Free
Bridge), and was never a toll bridge. Downstream of the Cobden Bridge is the Northam Railway Bridge, then the Northam Road Bridge, which was the first major
pre-stressed concrete bridge to be constructed in the United Kingdom. The southernmost, and newest, bridge on the Itchen is the Itchen Bridge, which is a toll
bridge.
</item 90>

<item 91>
Murrah River
Formed by the confluence of the Mumbulla Creek and Dry River, approximately southeast by south of Quaama, the Murrah River flows generally east, before flowing
into Murrah Lagoon and reaching its mouth into the Tasman Sea of the South Pacific Ocean north of Murrah Beach. The length of the course of the river varies
between and .
</item 91>

<item 92>
Clashmore
Clashmore (Irish "Clais Mhór") is a village in west County Waterford, Ireland. The village and surrounding district are very low lying, as the name Clais Mór
--- "The great hollow or trench" --- implies; elsewhere the land is rather hilly. It is also a parish in the Roman Catholic Diocese of Waterford and Lismore.
</item 92>

<item 93>
Kiewa River
The river rises near Clover Power Station, on the slopes of Mount Bogong, the highest mountain in Victoria at . The main river is formed by the confluence of
the Kiewa River East branch and West Kiewa River. The Kiewa River flows generally north northwest, joined by eleven minor tributaries, towards its confluence
with the Murray River, southeast of Albury and east of Wodonga. The main river descends over its course, sedately through cleared farming country downstream of
Mount Beauty; while the West Kiewa River descends over its course, in near-pristine ash and peppermint forest country where the flow is swift, upstream of the
town of Mount Beauty.
</item 93>

<item 94>
Plymouth
Rainfall tends to be associated with Atlantic depressions or with convection. The Atlantic depressions are more vigorous in autumn and winter and most of the
rain which falls in those seasons in the south-west is from this source. Average annual rainfall is around 980 millimetres (39 in). November to March have the
highest mean wind speeds, with June to August having the lightest winds. The predominant wind direction is from the south-west.
</item 94>

<item 95>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 95>

<item 96>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 96>

<item 97>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 97>

<item 98>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 98>

<item 99>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 99>

<item 100>
Lake Michigan–Huron
Lake Michigan -- Huron (also Huron -- Michigan) is the combined waters of Lake Michigan and Lake Huron, which are joined through the 5 - mile (8.0 km) wide, 20
- fathom (120 ft; 37 m) deep, open - water Straits of Mackinac. Huron and Michigan are hydrologically a single lake because the flow of water through the
straits keeps their water levels in near - equilibrium. (Although the flow is generally eastward, the water moves in either direction depending on local
conditions.) Combined, Lake Michigan -- Huron is the largest fresh water lake by area in the world. If Lake Huron and Lake Michigan are considered two separate
lakes, Lake Superior is larger than either.
</item 100>
=== END ITEM id=bbd4aad1770576d1 ===
