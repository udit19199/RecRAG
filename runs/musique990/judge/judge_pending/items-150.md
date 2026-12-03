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

This file has 4 items.

=== ITEM id=feb469e19be41a28 ===
Gold sentences and facts:
Sentence 0: The Bering Sea is separated from the Gulf of Alaska by the Alaska Peninsula. It covers over and is bordered on the east and northeast by Alaska, on the west by Russian Far East and the Kamchatka Peninsula, on the south by the Alaska Peninsula and the Aleutian Islands and on the far north by the Bering Strait, which connects the Bering Sea to the Arctic Ocean's Chukchi Sea. Bristol Bay is the portion of the Bering Sea which separates the Alaska Peninsula from mainland Alaska. The Bering Sea is named for Vitus Bering, a Danish navigator in Russian service, who in 1728 was the first European to systematically explore it, sailing from the Pacific Ocean northward to the Arctic Ocean.
  Fact 0.0: The Bering Sea is separated from the Gulf of Alaska by the Alaska Peninsula.
  Fact 0.1: The Bering Sea covers over (the quantity is missing from the source sentence).
  Fact 0.2: The Bering Sea is bordered on the east and northeast by Alaska.
  Fact 0.3: The Bering Sea is bordered on the west by the Russian Far East and the Kamchatka Peninsula.
  Fact 0.4: The Bering Sea is bordered on the south by the Alaska Peninsula and the Aleutian Islands.
  Fact 0.5: The Bering Sea is bordered on the far north by the Bering Strait.
  Fact 0.6: The Bering Strait connects the Bering Sea to the Arctic Ocean's Chukchi Sea.
  Fact 0.7: Bristol Bay is the portion of the Bering Sea which separates the Alaska Peninsula from mainland Alaska.
  Fact 0.8: The Bering Sea is named for Vitus Bering.
  Fact 0.9: Vitus Bering was a Danish navigator in Russian service.
  Fact 0.10: In 1728 Vitus Bering was the first European to systematically explore the Bering Sea.
  Fact 0.11: Vitus Bering sailed from the Pacific Ocean northward to the Arctic Ocean.
Sentence 1: Partridge Lake is a lake in the Yukon and British Columbia, Canada that is part of the Bering Sea drainage basin. The primary inflow, at the south, and outflow, at the north, is the Partridge River, which flows via Bennett Lake, the Nares River, Tagish Lake, the Tagish River and the Yukon River to the Bering Sea. A secondary inflow, at the southwest, is Jones Creek.
  Fact 1.0: Partridge Lake is a lake in the Yukon and British Columbia, Canada.
  Fact 1.1: Partridge Lake is part of the Bering Sea drainage basin.
  Fact 1.2: The primary inflow of Partridge Lake, at the south, is the Partridge River.
  Fact 1.3: The primary outflow of Partridge Lake, at the north, is the Partridge River.
  Fact 1.4: The Partridge River flows via Bennett Lake, the Nares River, Tagish Lake, the Tagish River and the Yukon River to the Bering Sea.
  Fact 1.5: A secondary inflow of Partridge Lake, at the southwest, is Jones Creek.

Retrieved items:
<item 1>
Northwest Territories
Located in northern Canada, the territory borders Canada's two other territories, Yukon to the west and Nunavut to the east, as well as three provinces: British
Columbia to the southwest, and Alberta and Saskatchewan to the south. It possibly meets Manitoba at a quadripoint to the extreme southeast, though surveys have
not been completed. It has a land area of 1,183,085 km2 (456,792 sq mi).Geographical features include Great Bear Lake, the largest lake entirely within Canada,
and Great Slave Lake, the deepest body of water in North America at 614 m (2,014 ft), as well as the Mackenzie River and the canyons of the Nahanni National
Park Reserve, a national park and UNESCO World Heritage Site. Territorial islands in the Canadian Arctic Archipelago include Banks Island, Borden Island, Prince
Patrick Island, and parts of Victoria Island and Melville Island. Its highest point is Mount Nirvana near the border with Yukon at an elevation of 2,773 m
(9,098 ft).
</item 1>

<item 2>
Parramatta River
The Parramatta River is an intermediate tide dominated, drowned valley estuary located in Sydney, New South Wales, Australia. With an average depth of , the
Parramatta River is the main tributary of Sydney Harbour, a branch of Port Jackson. Secondary tributaries include the smaller Lane Cove and Duck rivers.
</item 2>

<item 3>
Huntington Lake
Huntington Lake is a reservoir in Fresno County, California on Big Creek, located in the Sierra Nevada at an elevation of 2,120 meters (6955 ft). Several
smaller streams also flow into the lake and it receives additional water from the underground tunnels of Southern California Edison's Big Creek hydroelectric
project. Water from the lake flows into Big Creek, but some is diverted by underground tunnels to the Eastwood Powerhouse, which discharges into Shaver Lake.
</item 3>

<item 4>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 4>

<item 5>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 5>

<item 6>
Thousand Islands National Park
Thousand Islands National Park (established 1904), formerly known as the St. Lawrence Islands National Park, is located on the 1000 Islands Parkway in the
Thousand Islands Region of the Saint Lawrence River. The islands are actually the worn-down tops of ancient mountains. This region, the Frontenac Axis, connects
the Canadian Shield from Algonquin Park in Ontario to the Adirondack Mountains in New York.
</item 6>

<item 7>
Staaten River
The river rises of the western slopes of the Great Dividing Range approximately west of Cairns. The river flows generally northwest to the Staaten River
National Park and then west, joined by eleven minor tributaries before reaching its mouth and emptying into the Gulf of Carpentaria. From source to mouth the
river's waters overflow into intertwining lagoons that create an enormous wetland sanctuary for a vast array of unique wildlife and plants. When the rains of
the wet season cease, the Staaten River retreats from the floodplains and wetlands and becomes little more than a thread trickling down wide sand banks and a
string of important lagoon refuges. The river descends over its course.
</item 7>

<item 8>
Bras d'Or Yacht Club
The Bras d'Or Yacht Club is a yacht club in Baddeck, Nova Scotia. It is located on its namesake body of water, the Bras d'Or Lakes. The club was founded in
1904. Among its founding members were Gilbert Hovey Grosvenor, H. Percy Blanchard and Arthur Williams McCurdy. The clubhouse was constructed in 1913. Longtime
member J.A. McCurdy, while serving as Lieutenant Governor of Nova Scotia, donated the McCurdy Cup to the club. This cup serves as the club championship.
Alexander Graham Bell frequently attended club functions and even composed a song about it.
</item 8>

<item 9>
Alex Partridge
Alex Partridge (born 25 January 1981 in San Francisco) is a British rower, and an Olympic silver and bronze medallist.
</item 9>

<item 10>
Pine Island (Ontario)
Pine Island is an island of Northern Ontario, Canada, in the northwestern portion of Lake Huron, near the mouth of the St. Marys River, which connects Lake
Huron with Lake Superior. It has a mix of year-round and seasonal (cottage) residents. Some of them live near the island; and some of those neighbors live on
other smaller islands nearby. During the night, a nearby lighthouse blinks with an interval of approximately 3 seconds. The lighthouse is located on Matthew's
Island, used seasonally by the Matthew's family. This island is geographically close to St. Joseph Island.
</item 10>

<item 11>
Crabtree, Quebec
Crabtree is a municipality in the Lanaudière region of Quebec, Canada, part of the Joliette Regional County Municipality. It is located along the Ouareau River,
a right tributary of the L'Assomption River.
</item 11>

<item 12>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 12>

<item 13>
Dark Run
Dark Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through Union Township.
The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class D Wild Trout Waters. Eight species of
fish inhabit the stream. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the main soil is the Leck Kill soil. The stream
has several unnamed tributaries.
</item 13>

<item 14>
Paterson River
Paterson River, a perennial river that is part of the Hunter River catchment, is located in the Hunter and Mid North Coast regions of New South Wales,
Australia.
</item 14>

<item 15>
Stone Lakes National Wildlife Refuge
The Stone Lakes National Wildlife Refuge, located south of Sacramento, California, lies within the Sacramento-San Joaquin delta, the destination of thousands of
migrating waterfowl, shorebirds, and other water birds. The refuge was established in 1994.
</item 15>

<item 16>
Beardy River
Beardy River, a perennial river that is part of the Murray–Darling basin, is located in the New England region of New South Wales, Australia.
</item 16>

<item 17>
East Lake (Oregon)
East Lake is one of the twin lakes that occupy part of the Newberry Crater or caldera in Central Oregon, United States. It is located in the Deschutes National
Forest near the city of La Pine. The caldera was formed over 500,000 years ago from volcanic eruptions. East Lake's water comes from snow melt, rain fall, and
hot springs only. The average depth is , at the deepest point, and covers . East Lake is about higher in elevation and is to the east of its twin, Paulina Lake.
</item 17>

<item 18>
Santiago Dam
Santiago Dam (also known as Santiago Creek Dam) is an earth/rockfill dam across Santiago Creek in Orange County, in the U.S. state of California, forming Irvine
Lake. The earth dam and its reservoir serve for flood control and recreational purposes. It lies upstream (southeast) from the city of Orange and north of
Irvine. Irvine Lake is the largest body of fresh water entirely in Orange County.
</item 18>

<item 19>
Beaverdell
Beaverdell is an unincorporated settlement in the Monashee Country of the Southern Interior of British Columbia, Canada, which lies to the east of the Okanagan
Valley and north of the Boundary Country region. It is located midway along the West Kettle River between Kelowna and Rock Creek along British Columbia Highway
33.
</item 19>

<item 20>
Wapizagonke Lake
The Wapizagonke Lake is one of the bodies of water located the sector "Lac-Wapizagonke", in the city of Shawinigan, in the La Mauricie National Park, in the
region of Mauricie, in Quebec, in Canada.
</item 20>

<item 21>
Picard River
The Picard River is a river in Dominica. It rises on the northern slopes of Morne Diablotins, flowing northwest to reach the Caribbean Sea at Prince Rupert Bay
on the country's northwestern coast, close to the town of Portsmouth.
</item 21>

<item 22>
Finger Lakes
The Finger Lakes is a group of 11 long, narrow, roughly north -- south lakes in a region called the Finger Lakes region in Central New York, in the United
States. This region is defined as a bioregion and is a popular tourist destination.
</item 22>

<item 23>
Portage Diversion
The Portage Diversion () (also known as the Assiniboine River Floodway) is a water control structure on the Assiniboine River near Portage la Prairie, Manitoba,
Canada. The project was made as part of a larger attempt to prevent flooding in the Red River Valley. The Portage Diversion consists of two separate gates which
divert some of the flow of water in the Assiniboine River to a 29 km long diversion channel that empties into Lake Manitoba near Delta Beach. This helps prevent
flooding on the Assiniboine down river from the diversion, including in Winnipeg, where the Assiniboine River meets the Red River.
</item 23>

<item 24>
Duncan Lake (British Columbia)
Duncan Lake is a man-made reservoir lake in the Kootenay region of British Columbia, Canada, formed by Duncan Dam and about 45 km in length. It is fed by the
Duncan River, which forms part of the boundary between the Selkirk Mountains to the west and the Purcell Mountains to the east. Below Duncan Dam is the head of
Kootenay Lake.
</item 24>

<item 25>
Glossopteris Gully
Glossopteris Gully () is a steep-sided, narrow gully on the east side of Bainmedart Cove, Radok Lake, in the Prince Charles Mountains of Antarctica. A three-man
Australian National Antarctic Research Expeditions party camped near the mouth of the gully for a month in January–February, 1969. It was named by the Antarctic
Names Committee of Australia after the "Glossopteris" fossil plant found in the upper part of the gully.
</item 25>

<item 26>
Gore Bay, Ontario
During the summer months the population and activity of the town flourishes as boaters and tourists from around Ontario and the Great Lakes regions flock to the
area. The areas surrounding Gore Bay are quickly becoming popular with cottagers and vacationers during the summer months.
</item 26>

<item 27>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 27>

<item 28>
Powwow Pond
Powwow Pond is a water body in Rockingham County in southeastern New Hampshire, United States. The outlet of the pond is located in the town of East Kingston,
but most of the lake lies in the town of Kingston. The Powwow River, the outlet of the pond, flows to the Merrimack River in Amesbury, Massachusetts.
</item 28>

<item 29>
Lake of Bays
Lake of Bays is a township within the District Municipality of Muskoka, Ontario, Canada. The township, situated north of Toronto, is named after the Lake of
Bays. During the 2016 census, the township had a population of 3,167 and encompassed of land.
</item 29>

<item 30>
Lake Michigan–Huron
Lake Michigan -- Huron (also Huron -- Michigan) is the combined waters of Lake Michigan and Lake Huron, which are joined through the 5 - mile (8.0 km) wide, 20
- fathom (120 ft; 37 m) deep, open - water Straits of Mackinac. Huron and Michigan are hydrologically a single lake because the flow of water through the
straits keeps their water levels in near - equilibrium. (Although the flow is generally eastward, the water moves in either direction depending on local
conditions.) Combined, Lake Michigan -- Huron is the largest fresh water lake by area in the world. If Lake Huron and Lake Michigan are considered two separate
lakes, Lake Superior is larger than either.
</item 30>

<item 31>
Swampy Plain River
Swampy Plain River (and in some places Swampy Plains River), a perennial stream that is part of the Murray catchment within the Murray–Darling basin, is located
in the Snowy Mountains bioregion of New South Wales, Australia.
</item 31>

<item 32>
Lansdowne River
Lansdowne River, a watercourse of the Manning River catchment, is located in the Mid North Coast district of New South Wales, Australia.
</item 32>

<item 33>
Bedard Aspen Provincial Park
Bedard Aspen Provincial Park is a provincial park in British Columbia, Canada, located in the Cornwall Hills to the west of Cache Creek-Ashcroft in that
province's Thompson Country region. The valley of Hat Creek is to its west.
</item 33>

<item 34>
Lake Ontario
Lake Ontario is one of the five Great Lakes of North America. It is surrounded on the north, west, and southwest by the Canadian province of Ontario, and on the
south and east by the American state of New York, whose water boundaries meet in the middle of the lake. Ontario, Canada's most populous province, was named for
the lake. Many of Ontario's most populous cities, including Toronto, Canada's most populous city, and Hamilton, are on the lake's northern or western shores. In
the Huron language, the name Ontarí'io means "Lake of Shining Waters". Its primary inlet is the Niagara River from Lake Erie.  The last in the Great Lakes
chain, Lake Ontario serves as the outlet to the Atlantic Ocean via the Saint Lawrence River. It is the only Great Lake not to border the state of Michigan.
</item 34>

<item 35>
George W. Childs Recreation Site
The George W. Childs Recreation Site is a former Pennsylvania state park that is the site of a number of cascade waterfalls along Dingmans Creek; it has been
part of the Delaware Water Gap National Recreation Area since 1983. It is located in Dingmans Ferry in Delaware Township, Pike County, Pennsylvania and is named
for the late newspaper publisher George William Childs, whose widow deeded the land to the Commonwealth of Pennsylvania in 1912. The site contains three main
waterfalls: Factory Falls, Fulmer Falls and Deer Leap Falls and is a few miles upstream from Dingmans Falls and Silverthread Falls.
</item 35>

<item 36>
Winyah Bay
Winyah Bay is a coastal estuary that is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River in Georgetown County, in
eastern South Carolina. Its name comes from the Winyaw, who used to inhabit the region during the eighteenth century. The historic port city of Georgetown is
located on the bay, and the bay generally serves as the terminating point for the Grand Strand.
</item 36>

<item 37>
Pambula River
Pambula River rises in timbered highlands near the locality of Lochiel and flows generally east, flowing through Pambula Lake, before reaching its mouth into
the Tasman Sea of the South Pacific Ocean near the locality of Pambula Beach. The river descends over its course.
</item 37>

<item 38>
Georgian Bay
Georgian Bay (French: Baie Georgienne) is a large bay of Lake Huron, located entirely within Ontario, Canada. The main body of the bay lies east of the Bruce
Peninsula and Manitoulin Island. To its northwest is the North Channel.
</item 38>

<item 39>
Lake Superior
Lake Superior is the largest of the Great Lakes of North America. The lake is shared by the Canadian province of Ontario to the north, the US state of Minnesota
to the west, and Wisconsin and the Upper Peninsula of Michigan to the south. It is generally considered the largest freshwater lake in the world by surface
area. It is the world's third - largest freshwater lake by volume and the largest by volume in North America. The furthest north and west of the Great Lakes
chain, Superior has the highest elevation and drains into the St. Mary's River.
</item 39>

<item 40>
Redberry Lake (Saskatchewan)
Redberry Lake is a lake near Hafford, Saskatchewan, Canada. It is a medium-sized saline lake within an area characterized by mostly freshwater aquatic
environments. The lake makes up the core protected area of the Redberry Lake (UNESCO) Biosphere Reserve, and is a federal bird sanctuary of the same name. A
small regional park is situated at the north west corner of the lake. The countryside surrounding Redberry Lake is typical of the aspen parkland biome of which
it is a part.
</item 40>

<item 41>
Lake District
The Lake District is located entirely within the county of Cumbria. All the land in England higher than 3,000 feet (914 m) above sea level lies within the
National Park, including Scafell Pike, the highest mountain in England. It also contains the deepest and longest bodies of water in England, Wast Water and
Windermere.
</item 41>

<item 42>
Contoocook Lake
Contoocook Lake () is a water body located in Cheshire County in southwestern New Hampshire, United States, in the towns of Jaffrey and Rindge. The lake, along
with Pool Pond, forms the headwaters of the Contoocook River, which flows north to the Merrimack River in Penacook, New Hampshire.
</item 42>

<item 43>
Plymouth
Plymouth lies between the River Plym to the east and the River Tamar to the west; both rivers flow into the natural harbour of Plymouth Sound. Since 1967, the
unitary authority of Plymouth has included the, once independent, towns of Plympton and Plymstock which lie along the east of the River Plym. The River Tamar
forms the county boundary between Devon and Cornwall and its estuary forms the Hamoaze on which is sited Devonport Dockyard.
</item 43>

<item 44>
Walker Pond
Walker Pond is a body of water in Sturbridge, Massachusetts, situated off Route 49 on the way to Wells State Park.
</item 44>

<item 45>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 45>

<item 46>
J. Percy Priest Dam
J. Percy Priest Dam is a dam in north central Tennessee at river mile 6.8 of the Stones River, a tributary of the Cumberland. It is located about ten miles
(16 km) east of downtown Nashville. The reservoir behind the dam is Percy Priest Lake. It is one of four major flood control reservoirs for the Cumberland; the
others being Wolf Creek Dam, Dale Hollow Dam, and Center Hill Dam.
</item 46>

<item 47>
Napan River
The Napan River in Canada is a tributary of the Miramichi River in New Brunswick, Canada. The river rises several kilometres southwest of Chatham in central
Northumberland County and flows northeast into the Miramichi River at Napan Bay. Four bridges cross the river at various points: at Hannah Lane, Highway 11,
Johnston Lane, and Highway 117. There was also once a crossing at White Lane. At one time, these bridges were covered, although all have been upgraded to steel
and concrete structures.
</item 47>

<item 48>
Darling Scarp
The Darling Scarp, also referred to as the Darling Range or Darling Ranges, is a low escarpment running north-south to the east of the Swan Coastal Plain and
Perth, Western Australia. The escarpment extends generally north of Bindoon, to the south of Pemberton. The adjacent Darling Plateau goes easterly to include
Mount Bakewell near York and Mount Saddleback near Boddington. It was named after the Governor of New South Wales Lieutenant-General Ralph Darling.
</item 48>

<item 49>
Partridge Lake (BC-Yukon)
Partridge Lake is a lake in the Yukon and British Columbia, Canada that is part of the Bering Sea drainage basin. The primary inflow, at the south, and outflow,
at the north, is the Partridge River, which flows via Bennett Lake, the Nares River, Tagish Lake, the Tagish River and the Yukon River to the Bering Sea. A
secondary inflow, at the southwest, is Jones Creek.
</item 49>

<item 50>
Golden Lakes, Florida
Golden Lakes was a census-designated place (CDP) in Palm Beach County, Florida, United States. The population was 6,694 at the 2000 census.
</item 50>

<item 51>
Seal River (Manitoba)
The Seal River is a river in the Northern Region of Manitoba, Canada. It travels from Shethanei Lake to the Hudson Bay. The river was nominated for the Canadian
Heritage Rivers System in 1987 and was officially listed in 1992.
</item 51>

<item 52>
Hargrave River (Nunavut)
The Hargrave River is a river in the Arctic Ocean drainage basin in Kitikmeot Region, Nunavut, Canada. It is on the Kent Peninsula, and has its mouth on Dease
Strait.
</item 52>

<item 53>
Philby's partridge
Philby's partridge or Philby's rock partridge ("Alectoris philbyi"), is a relative of the chukar, red-legged partridge and barbary partridges and is native to
southwestern Saudi Arabia and northern Yemen. Although similar in appearance to other "Alectoris" species, Philby's partridge can be distinguished by its black
cheeks and throat. Although not currently listed as an endangered species, the Arab Spring and destruction of its fragile habitat in the tribal areas of
Northern Yemen had led to concerns about the survival of this species. The name commemorates the British explorer St John Philby.
</item 53>

<item 54>
Little Crooked Run
Little Crooked Run is a tributary of Tomhicken Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North
Union Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. The
main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pottsville Formation and the main soil is the Hazleton soil.
</item 54>

<item 55>
Lac-Matapédia, Quebec
Lac-Matapédia is an unorganized territory in the Bas-Saint-Laurent region of Quebec, Canada. It is named after and located on the northern shores of Lake
Matapedia in the Matapédia Valley.
</item 55>

<item 56>
Bulletin Board (album)
Bulletin Board (Bell Records Catalog number: Bell #1137) is the eighth and last studio album recorded by The Partridge Family and originally released by Bell
Records. The album was recorded between July and September 1973 and released in October 1973. "Bulletin Board" was the first Partridge Family album to fail to
chart on the "Billboard" 200 album chart. "Looking For A Good Time" b/w "Money Money" was released as a single in November 1973 (Bell Records Catalog number:
Bell 45-414), but failed to chart. This was the last regular U.S. Partridge Family single.
</item 56>

<item 57>
Tatla Lake
Tatla Lake is a freshwater lake in the West Chilcotin area of British Columbia, Canada, situated just east of the community of Tatla Lake, British Columbia.
This long, narrow lake, known for good kokanee fishing, is part of the Fraser River drainage basin.
</item 57>

<item 58>
Lake Jabs
Lake Jabs is a small lake next east of Club Lake in the central part of Breidnes Peninsula, Vestfold Hills, Antarctica. The area was photographed by U.S. Navy
Operation Highjump (1946–47), Australian National Antarctic Research Expeditions (1954–58) and the Soviet Antarctic Expedition (1956). The lake was named by the
Antarctic Names Committee of Australia after B.V. Jabs, a weather observer at nearby Davis Station in 1961.
</item 58>

<item 59>
Lake Helena
Lake Helena is a body of water along Prickly Pear Creek in the Helena Valley of Lewis and Clark County in southwestern Montana. It is in size and is above sea
level.
</item 59>

<item 60>
Sundance Beach
Sundance Beach is a summer village in Alberta, Canada. It is located on the northern shore of Pigeon Lake. Mission Beach is a locality within the summer
village.
</item 60>

<item 61>
Lake Manzala
Lake Manzala ( "baḥīrat manzala"), also Manzaleh, is a brackish lake, sometimes called a lagoon, in northeastern Egypt on the Nile Delta near Port Said and a
few miles from the ancient ruins at Tanis. It is the largest of the northern deltaic lakes of Egypt. As of 2008 it is 47 km long and 30 km wide.
</item 61>

<item 62>
Kakisa Lake
Kakisa Lake is a large lake located in the Northwest Territories, Canada. It is fed by the Kakisa River, and near to the community of Kakisa. An outcropping of
the Kakisa Formation occurs along the side of this lake.
</item 62>

<item 63>
Lake George, New York
Lake George is a town in Warren County, New York, United States. The population was 3,578 at the 2000 census. The town is named after the lake, Lake George.
Within the town is a village also named Lake George. The town is part of the Glens Falls Metropolitan Statistical Area.
</item 63>

<item 64>
Indianford, Wisconsin
Indianford (also Fosters Ferry, Fulton Center, Indian Ford, Morses Landing) is an unincorporated community located in the town of Fulton in Rock County,
Wisconsin, United States, on the Rock River. The Rock River is dammed at Indianford; this creates Lake Koshkonong upstream from the dam.
</item 64>

<item 65>
Frozen Run
Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township.
The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of
the watershed are impaired due to siltation. The stream has several unnamed tributaries.
</item 65>

<item 66>
Clayton Lake State Park
Visitor activities include picnicking, camping, and fishing at the lake, as well as viewing one of the most extensive dinosaur trackways in North America.
Clayton Lake was created by the New Mexico Department of Game and Fish in 1955 as a fishing lake and winter waterfowl resting area.
</item 66>

<item 67>
Silver Lake (Harrisville, New Hampshire)
Silver Lake is a water body located in Cheshire County in southwestern New Hampshire, United States, in the towns of Harrisville and Nelson. Water from Silver
Lake flows via Minnewawa Brook and The Branch to the Ashuelot River, a tributary of the Connecticut River.
</item 67>

<item 68>
Lambly Creek
Lambly Creek is located in the Okanagan region of British Columbia. The creek flows into Okanagan Lake from the west across from Kelowna. Lambly Creek is also
known as Bear Creek. In 1876, gold was discovered in the Creek. The creek was mined for gold. Gold Nuggets with a $5 value have been recovered from the creek.
</item 68>

<item 69>
Panega Glacier
Panega Glacier (Lednik Panega \'led-nik 'pa-ne-ga\) on Varna Peninsula, Livingston Island in the South Shetland Islands, Antarctica is situated southeast of the
northeastern portion of Saedinenie Snowfield, south of Rose Valley Glacier, southwest of Debelt Glacier and north of lower Kaliakra Glacier. It drains the
southeast slopes of Vidin Heights and flows into Moon Bay between Helis Nunatak and Perperek Knoll. The glacier extends in the southeast-northwest direction,
and in the southwest-northeast direction. It is named after Zlatna Panega River in northern Bulgaria.
</item 69>

<item 70>
Colville Lake (Northwest Territories)
Colville Lake is the 20th largest lake in Canada's Northwest Territories. The lake is located 100 km (62 mi) northwest of Great Bear Lake in the Sahtu Region.
The lake has a perimeter of 121 km (75 mi) and a net area of 416 km² (161 sq mi) and a total area of 439 km² (169 sq mi).
</item 70>

<item 71>
Lake Ainslie
Lake Ainslie on Cape Breton Island is the largest natural freshwater lake in Nova Scotia. The Southwest Margaree River starts at the lake and empties into the
Gulf of Saint Lawrence. The lake is approximately 20 km long and averages 5 km in width.
</item 71>

<item 72>
Candlewick Lake, Illinois
Candlewick Lake is an unincorporated, gated community in Boone County, Illinois, United States. Candlewick Lake is located between Poplar Grove and Timberlane;
the community includes a lake with the same name. It is part of the Rockford, Illinois Metropolitan Statistical Area.
</item 72>

<item 73>
Clearwater River (Quebec)
The Clearwater River (in French: Rivière à l'Eau Claire) is a river flowing on the east shore of Lake Guillaume-Delisle (formerly designated "Richmond Gulf"),
which empties into the Hudson Bay. The "Clearwater River" is located in Nunavik, in the west of the Labrador peninsula, in the administrative region of
Nord-du-Québec, in Quebec, in Canada. This river drains Clearwater Lake into Lac Guillaume-Delisle.
</item 73>

<item 74>
Beaurivage River
The Beaurivage River is a river in Quebec that flows from Thetford Mines and empties in the Chaudière River, near Saint-Romuald, Quebec. It is a body of water
mostly known for its annual canoe race beginning at Saint-Patrice-de-Beaurivage, Quebec and finishing at Saint-Gilles, Quebec.
</item 74>

<item 75>
Tathlina Lake
Tathlina Lake is a large, shallow lake, located in the Northwest Territories, Canada. An outcropping of the Kakisa Formation occurs along the side of this lake.
</item 75>

<item 76>
West Branch Run
West Branch Run (also known as West Branch Little Fishing Creek ) is a tributary of Little Fishing Creek in Lycoming County and Columbia County, in
Pennsylvania, in the United States. It is approximately long and flows through Jordan Township, Lycoming County and . The area of the stream's watershed is .
The stream's only named tributary is Shingle Run. West Branch Run flows through a valley known as California Hollow, which is listed as a "locally significant
site" on the Columbia County Natural Areas Inventory. The Shoemaker Covered Bridge also crosses the stream, as does at least one other bridge in Lycoming
County.
</item 76>

<item 77>
Veliko Plivsko Lake
Veliko Plivsko Lake is a part artificial, part natural lake of Bosnia and Herzegovina. It is located in the municipality of Jajce.
</item 77>

<item 78>
Spring Lake, Alberta
Spring Lake, originally named Edmonton Beach, is a village in central Alberta, Canada. It is located on the eastern shore of Spring Lake, approximately and west
of the cities of Spruce Grove and Edmonton respectively. Hasse Lake is located southwest of Spring Lake. It was known as the Summer Village of Edmonton Beach
from 1959 to 1999.
</item 78>

<item 79>
Black Lake (Michigan)
Black Lake is located in Cheboygan and Presque Isle counties in northern Michigan, United States. With a surface area of , it is the seventh largest inland lake
in Michigan. The largest body of water in the Black River watershed, it drains through the Lower Black and Cheboygan rivers into Lake Huron. Black Lake is a
summer destination for many families from the suburban Detroit area and from other nearby states as well as residents of the neighboring town of Onaway.
</item 79>

<item 80>
Lake District
The Lake District, also known as the Lakes or Lakeland, is a mountainous region in North West England. A popular holiday destination, it is famous for its
lakes, forests and mountains (or fells) and its associations with the early 19th century writings of William Wordsworth and the other Lake Poets, Beatrix
Potter, and John Ruskin. A National Park was established in 1951 and, following a minor extension in 2016, now covers an area of approximately 2,362 square
kilometres. It was designated as a UNESCO World Heritage Site in 2017.
</item 80>

<item 81>
Copake Lake, New York
Copake Lake is a community (and census-designated place) in southern Columbia County, New York, United States. The population was 823 at the 2010 census.
</item 81>

<item 82>
Crooked Run (Catawissa Creek tributary)
Crooked Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North Union
Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. However,
it is impaired by atmospheric deposition. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pocono Formation and the main
soils are the Leck Kill soil and the Hazleton soil.
</item 82>

<item 83>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 83>

<item 84>
Poplar Beach Resort Water Aerodrome
Poplar Beach Resort Water Aerodrome, , was located adjacent to Poplar Beach, British Columbia, Canada. The airport was listed as abandoned in the 15 March 2007
Canada Flight Supplement.
</item 84>

<item 85>
Wollaston Peninsula
The Wollaston Peninsula (previously, Wollaston Land) is a west-pointing peninsula located on southwestern Victoria Island, Canada. It is bordered by Prince
Albert Sound to the north, Amundsen Gulf to the west and Dolphin and Union Strait to the south. Most of the peninsula lies in Nunavut's Kitikmeot Region but a
smaller portion lies within the Northwest Territories's Inuvik Region. The peninsula is long, and between wide. Its westernmost point is Cape Baring.
</item 85>

<item 86>
Silver Lake (Madison, New Hampshire)
Silver Lake is a water body located in Carroll County in eastern New Hampshire, United States, in the town of Madison. The village of Silver Lake within Madison
lies at the north end of the lake. Water from Silver Lake flows via the West Branch, through the Ossipee Pine Barrens to Ossipee Lake and ultimately to the Saco
River in Maine.
</item 86>

<item 87>
Tarka River
The Tarka River is a river in the Eastern Cape, South Africa. Along with the Baviaans River, Grootbrak River and Kat River it is a major eastern tributary of
the Great Fish River. The Lake Arthur Dam and the Kommandodrif Dam are located in this river. The latter is included in the Commando Drift Nature Reserve.
</item 87>

<item 88>
Lake Urana Nature Reserve
The Lake Urana Nature Reserve is a protected nature reserve situated adjacent to Lake Urana, a salt lake, that is located in the Riverina region of New South
Wales in eastern Australia. The reserve is situated near the rural locality of . The lake is shallow and intermittently filled by flooding that forms in a
natural depression. The lake fills every 10 to 20 years and retains water for several years; with no natural outflow, it is drained via evaporation.
</item 88>

<item 89>
Lac-Pythonga, Quebec
Lac-Pythonga is an unorganized territory in the Outaouais region of Quebec, Canada. It surrounds Lake Pythonga and is the largest of the five unorganized
territories in the La Vallée-de-la-Gatineau Regional County Municipality.
</item 89>

<item 90>
Barcoongere River
Barcoongere River, a watercourse of the Wooli Wooli River catchment, is located in the Northern Rivers region of New South Wales, Australia.
</item 90>

<item 91>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 91>

<item 92>
Lake Miers
Lake Miers () is a small lake in Miers Valley, Antarctica, lying east of the snouts of Miers Glacier and Adams Glacier, and filled by meltwater from these
glaciers. A stream from the lake flows down the valley in the warmest weather to reach the coast of Victoria Land. The lake was named after Miers Glacier in
1957 by the New Zealand Blue Glacier Party of the Commonwealth Trans-Antarctic Expedition, 1956–58.
</item 92>

<item 93>
Lost Seal Stream
Lost Seal Stream () is a glacial meltwater stream, long, draining from the west margin of Commonwealth Glacier into the northeast end of Lake Fryxell, in Taylor
Valley, Victoria Land, Antarctica. The name was suggested by Diane McKnight, leader of a United States Geological Survey team that studied the hydrology of
streams flowing into Lake Fryxell in several seasons, 1987–94, and commemorates the encounter with a living Weddell seal. The seal wandered into the area north
of Lake Fryxell during November 1990 and was evacuated by helicopter to New Harbour after it entered the camp area. A mummified seal is prominent at the mouth
of the stream.
</item 93>

<item 94>
Devil Hole Run
Devil Hole Run (also known as Devil's Hole Run) is a tributary of Little Fishing Creek in Columbia County, Pennsylvania, in the United States. It is
approximately long and flows through Pine Township. The stream is mostly surrounded by forested land and it is part of a Locally Significant Area listed on the
Columbia County Natural Areas Inventory. It has a single named tributary. Plantlife common in the vicinity of the stream include hemlock trees. Trout inhabit
the stream itself.
</item 94>

<item 95>
Deddick River
The Deddick River is a perennial river of the Snowy River catchment, located in the Alpine region of the Australian state of Victoria.
</item 95>

<item 96>
Montana
Montana contains thousands of named rivers and creeks, 450 miles (720 km) of which are known for "blue-ribbon" trout fishing. Montana's water resources provide
for recreation, hydropower, crop and forage irrigation, mining, and water for human consumption. Montana is one of few geographic areas in the world whose
rivers form parts of three major watersheds (i.e. where two continental divides intersect). Its rivers feed the Pacific Ocean, the Gulf of Mexico, and Hudson
Bay. The watersheds divide at Triple Divide Peak in Glacier National Park.
</item 96>

<item 97>
Poe Dam
Poe Dam is a concrete gravity hydroelectric diversion dam on the North Fork Feather River, about north of Lake Oroville in Butte County, California in the
United States. Completed in 1959, the dam is the lowermost component of the Pacific Gas and Electric Company's Feather River Canyon Power Project, a system of
10 hydroelectric stations along the North Fork. The dam is high and long, with water flows controlled by four radial gates.
</item 97>

<item 98>
Pelican Rapids, Manitoba
Pelican Rapids is a community in the Canadian province of Manitoba. The Shoal River 65A Indian Reserve is adjacent to the community and is home to some members
of the Sapotaweyak Cree Nation.
</item 98>

<item 99>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 99>

<item 100>
Upper Klamath Lake
Upper Klamath Lake (sometimes called Klamath Lake) (Klamath:? ews, ``lake '') is a large, shallow freshwater lake east of the Cascade Range in south - central
Oregon in the United States. The largest body of fresh water by surface area in Oregon, it is approximately 25 miles (40 km) long and 8 miles (13 km) wide and
extends northwest from the city of Klamath Falls. It sits at an average elevation of 4,140 feet (1,260 m).
</item 100>
=== END ITEM id=feb469e19be41a28 ===

=== ITEM id=dc36b6904259e827 ===
Gold sentences and facts:
Sentence 0: Brooklyn College is a public college in Brooklyn, New York City. It is part of the City University of New York.
  Fact 0.0: Brooklyn College is a public college in Brooklyn, New York City.
  Fact 0.1: Brooklyn College is part of the City University of New York.
Sentence 1: Ernest Glenn McClain (August 6, 1918 Massillon, Ohio - April 25, 2014 Washington, DC) was professor emeritus of music at Brooklyn College. McClain is known for his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical texts. His writings offer a musical-mathematical explanation of crucial passages in texts of world literature, including the Bible, the Rig Veda, the Egyptian Book of the Dead, and Plato. All of these passages deal with numbers that he claimed had either been ignored or misinterpreted throughout the centuries. McClain's explanation is based on the meanings of these numbers within the context of the quadrivium, the four ancient mathematical disciplines of arithmetic, music, geometry and astronomy. His discovery of identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and Greece, suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe. His work provides much of the missing mathematical detail for what scholars often call the Music of the Spheres.
  Fact 1.0: Ernest Glenn McClain was born August 6, 1918 in Massillon, Ohio.
  Fact 1.1: Ernest Glenn McClain died April 25, 2014 in Washington, DC.
  Fact 1.2: Ernest Glenn McClain was professor emeritus of music at Brooklyn College.
  Fact 1.3: Ernest Glenn McClain is known for his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical texts.
  Fact 1.4: McClain's writings offer a musical-mathematical explanation of crucial passages in texts of world literature.
  Fact 1.5: The texts of world literature include the Bible, the Rig Veda, the Egyptian Book of the Dead, and Plato.
  Fact 1.6: All of these passages deal with numbers that McClain claimed had either been ignored or misinterpreted throughout the centuries.
  Fact 1.7: McClain's explanation is based on the meanings of these numbers within the context of the quadrivium.
  Fact 1.8: The quadrivium is the four ancient mathematical disciplines of arithmetic, music, geometry and astronomy.
  Fact 1.9: McClain discovered identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and Greece.
  Fact 1.10: McClain's discovery suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe.
  Fact 1.11: McClain's work provides much of the missing mathematical detail for what scholars often call the Music of the Spheres.

Retrieved items:
<item 1>
University of Notre Dame
It also operates facilities in Chicago and Cincinnati for its executive MBA program. Additionally, the Alliance for Catholic Education program offers a Master
of Education program where students study at the university during the summer and teach in Catholic elementary schools, middle schools, and high schools across
the Southern United States for two school years.
</item 1>

<item 2>
Vern McGrew
McGrew undertook post-graduate study at the University of Texas and later the University of Texas Law School. He signed up for military service from 1954 to
1956. He did not take part in athletics in his later life and instead used his studies to gain a placement at Humble Oil, at which he spent 30 years of his
working life. He retired in the 1980s and lived until the age of 82. He died at Methodist Hospital in Houston.
</item 2>

<item 3>
Yoko Matsuoka McClain
Yoko Matsuoka McClain (January 1, 1924 – November 2, 2011) was a Japanese-born American professor of Japanese language and literature at the University of
Oregon. She was the granddaughter of Japanese novelist, Natsume Sōseki, from her maternal lineage.
</item 3>

<item 4>
Oklahoma City
Oklahoma City Community College in south Oklahoma City is the second-largest community college in the state. Rose State College is located east of Oklahoma City
in suburban Midwest City. Oklahoma State University–Oklahoma City is located in the "Furniture District" on the Westside. Northeast of the city is Langston
University, the state's historically black college (HBCU). Langston also has an urban campus in the eastside section of the city. Southern Nazarene University,
which was founded by the Church of the Nazarene, is a university located in suburban Bethany, which is surrounded by the Oklahoma City city limits.
</item 4>

<item 5>
Jack Clay
A graduate of the Northwestern University school of speech under Alvina Krause, Clay taught at Oberlin College (1956 - 1957), the University of Miami (1957 -
1961), and the University of South Florida (1961 - 1966). He also headed the Professional Actors Training Programs at Southern Methodist University (1966 -
1986) and the University of Washington (1986 - 1991.) While in Dallas, He founded "Stage #1," a professional acting company, and served as its artistic director
for eight years.
</item 5>

<item 6>
McNary High School
McNary High School is a public high school located in Keizer, Oregon, United States. It is named for Charles L. McNary, a U.S. Senator who was from the Keizer
area.
</item 6>

<item 7>
Robert Khayat
Robert Conrad "Bob" Khayat (born April 18, 1938) was the 15th Chancellor of the University of Mississippi. He was appointed in 1995. Khayat, a former student of
the University of Mississippi, is the only Chancellor of the university to be a member of the Student Hall of Fame there. He has B.A. and J.D. degrees from the
University of Mississippi and a LL.M. degree from Yale University.
</item 7>

<item 8>
Ernest G. McClain
Ernest Glenn McClain (August 6, 1918 Massillon, Ohio - April 25, 2014 Washington, DC) was professor emeritus of music at Brooklyn College. McClain is known for
his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical
texts. His writings offer a musical-mathematical explanation of crucial passages in texts of world literature, including the Bible, the Rig Veda, the Egyptian
Book of the Dead, and Plato. All of these passages deal with numbers that he claimed had either been ignored or misinterpreted throughout the centuries.
McClain's explanation is based on the meanings of these numbers within the context of the quadrivium, the four ancient mathematical disciplines of arithmetic,
music, geometry and astronomy. His discovery of identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and
Greece, suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe. His work provides
much of the missing mathematical detail for what scholars often call the Music of the Spheres.
</item 8>

<item 9>
Oklahoma City
While not in Oklahoma City proper, other large employers within the MSA region include: Tinker Air Force Base (27,000); University of Oklahoma (11,900);
University of Central Oklahoma (2,900); and Norman Regional Hospital (2,800).
</item 9>

<item 10>
Emmanuel Christian Seminary
Emmanuel Christian Seminary (formerly Emmanuel School of Religion) is the graduate theological seminary of Milligan College. The school is located near Johnson
City, Tennessee, United States in Elizabethton, Tennessee city limits and in the community of Milligan. The seminary was founded in 1965 as an freestanding
institution, though closely related to Milligan College, but became one of the graduate schools of the college in July 2015. It was founded by church leaders
and scholars within the Christian churches and churches of Christ and the Christian Church (Disciples of Christ) who recognized the need for a seminary rooted
in the heritage of the Stone-Campbell wing of the Reformed tradition while still engaging in theological preparation for ministers. The seminary's campus is
located on a hill overlooking the Appalachian Mountains of northeast Tennessee.
</item 10>
=== END ITEM id=dc36b6904259e827 ===

=== ITEM id=5ffffbbe4b2db1da ===
Gold sentences and facts:
Sentence 0: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 0.0: Casa Loma (Spanish for 'Hill House') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 0.1: Casa Loma is now a historic house museum and landmark.
  Fact 0.2: Casa Loma was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt.
  Fact 0.3: The architect of Casa Loma was E. J. Lennox.
  Fact 0.4: E. J. Lennox designed several other city landmarks.
  Fact 0.5: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
Sentence 1: Sleep Is The Enemy is the third studio album by Canadian rock band Danko Jones. The album was released on February 17, 2006 in Europe and February 21 in Canada. The album was released in the US on May 23. "She's Drugs" was featured in the Swedish vampire film "Frostbiten". "Baby Hates Me" served as the theme song for WWE Backlash.
  Fact 1.0: Sleep Is The Enemy is the third studio album by Canadian rock band Danko Jones.
  Fact 1.1: Sleep Is The Enemy was released on February 17, 2006 in Europe.
  Fact 1.2: Sleep Is The Enemy was released in Canada on February 21.
  Fact 1.3: Sleep Is The Enemy was released in the US on May 23.
  Fact 1.4: 'She's Drugs' was featured in the Swedish vampire film Frostbiten.
  Fact 1.5: 'Baby Hates Me' served as the theme song for WWE Backlash.
Sentence 2: Danko Jones is a Canadian rock trio from Toronto, Ontario. The band consists of Danko Jones (vocals/guitar), John 'JC' Calabrese (bass guitar) and Rich Knox (drums). The band's rock music includes elements of punk and they are known for their humorous lyrics and energetic live shows.
  Fact 2.0: Danko Jones is a Canadian rock trio from Toronto, Ontario.
  Fact 2.1: The band Danko Jones consists of Danko Jones (vocals/guitar).
  Fact 2.2: The band Danko Jones consists of John 'JC' Calabrese (bass guitar).
  Fact 2.3: The band Danko Jones consists of Rich Knox (drums).
  Fact 2.4: The band's rock music includes elements of punk.
  Fact 2.5: The band is known for its humorous lyrics.
  Fact 2.6: The band is known for its energetic live shows.

Retrieved items:
<item 1>
Armor for Sleep
Armor for Sleep was an American rock band from New Jersey, formed in 2001. They disbanded in 2009. Their final lineup consisted of lead vocalist, guitarist, and
songwriter Ben Jorgensen, lead guitarist PJ DeCicco, bassist Anthony DiIonno and drummer Nash Breen.
</item 1>

<item 2>
Sleep Is the Enemy
Sleep Is The Enemy is the third studio album by Canadian rock band Danko Jones. The album was released on February 17, 2006 in Europe and February 21 in Canada.
The album was released in the US on May 23. "She's Drugs" was featured in the Swedish vampire film "Frostbiten". "Baby Hates Me" served as the theme song for
WWE Backlash.
</item 2>

<item 3>
Born a Lion
Born A Lion is the debut album by Canadian rock band Danko Jones. The album debuted at #51 on the Canadian Albums Chart.
</item 3>

<item 4>
Never Too Loud
Never Too Loud is the fourth studio album by Canadian hard rock band Danko Jones. It was recorded at Studio 606 in Los Angeles, with the Grammy Award winning
record producer Nick Raskulinecz.
</item 4>

<item 5>
Allandale (Toronto)
Allandale is a historic house in Toronto, Ontario, Canada. It was built by prominent brewer Enoch Turner in 1856 on Sherbourne Street just north of Dundas St..
When it was built this was the fringe of the town, and the house is rural in appearance with a style common to rural Ontario in this period. The house was named
after William Allan, who had owned the large Moss Park estate upon which the house was built.
</item 5>

<item 6>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 6>

<item 7>
Casa Loma
Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum
and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other
city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
</item 7>

<item 8>
Hotels in Toronto
Hotels in Toronto have been some of the most prominent buildings in the city and the hotel industry is one of the city's most important. The Greater Toronto
Area has 183 hotels with a total of almost 36,000 rooms. In 2010, there were 8.9 million room nights sold. Toronto is a popular tourist destination, with it
having the 6th highest room occupancy rate in North America, but about two thirds of rooms are taken by commercial, government, or convention travellers.
</item 8>

<item 9>
Danko Jones
Danko Jones is a Canadian rock trio from Toronto, Ontario. The band consists of Danko Jones (vocals/guitar), John 'JC' Calabrese (bass guitar) and Rich Knox
(drums). The band's rock music includes elements of punk and they are known for their humorous lyrics and energetic live shows.
</item 9>

<item 10>
Corus Quay
Corus Quay, originally named First Waterfront Place, is an eight-storey commercial office tower located on a waterfront site in Toronto, Ontario, Canada. The
building is the first major development planned for the East Bayfront district, and completed construction at the foot of Jarvis Street. Corus Quay is Corus
Entertainment's new Toronto headquarters, consolidating its 10 locations and 1,200 employees into one site. The building was being developed by the Toronto
Economic Development Corporation (TEDCO), a city agency. Funding for the project came from TEDCO's equity, city loans and a million contribution from the city
contributed via Waterfront Toronto.
</item 10>
=== END ITEM id=5ffffbbe4b2db1da ===

=== ITEM id=c1037550d01e19d7 ===
Gold sentences and facts:
Sentence 0: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 0.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 0.1: The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia.
  Fact 0.2: From the mid-18th century, the Al Saud were imbued with the religious zeal of the Wahhabi Islamic movement.
  Fact 0.3: From the mid-18th century, the Al Saud became aggressively expansionist.
  Fact 0.4: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 0.5: Between 1902 and 1927, the Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 0.6: The wars of conquest resulted in Abdulaziz establishing the Kingdom of Saudi Arabia in 1930.
Sentence 1: The association was founded in spring 1983 by Yehuda Meir Indor and Cantors. Aharon Davidi, an Israeli general, was invited to be the first director of the organisation. Most of the volunteers arrived in Israel as part of the organization from the United States and from France. Volunteers are employed in a few weeks the IDF workshops – usually related jobs in maintenance and Logistics. Most volunteers from the US come in groups organized by a US-based non-profit organization Volunteers for Israel. However, Sar-El had 881 volunteers from the United States in 2015.
  Fact 1.0: The association was founded in spring 1983.
  Fact 1.1: The association was founded by Yehuda Meir Indor and Cantors.
  Fact 1.2: Aharon Davidi, an Israeli general, was invited to be the first director of the organisation.
  Fact 1.3: Most of the volunteers arrived in Israel as part of the organization from the United States and from France.
  Fact 1.4: Volunteers are employed for a few weeks in the IDF workshops.
  Fact 1.5: The volunteer jobs in the IDF workshops are usually related to maintenance and logistics.
  Fact 1.6: Most volunteers from the US come in groups organized by a US-based non-profit organization, Volunteers for Israel.
  Fact 1.7: Sar-El had 881 volunteers from the United States in 2015.
Sentence 2: Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎ Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea. It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally unrecognized.[note 1]
  Fact 2.0: Israel, officially the State of Israel, is a sovereign state in Western Asia.
  Fact 2.1: Israel's name is pronounced /ˈɪzreɪəl/ or /ˈɪzriːəl/.
  Fact 2.2: Israel's Hebrew name is יִשְׂרָאֵל, transliterated Yisrā'el.
  Fact 2.3: Israel's Arabic name is إِسْرَائِيل, transliterated Isrāʼīl.
  Fact 2.4: Israel's official Hebrew name is מְדִינַת יִשְׂרָאֵל, transliterated Medīnat Yisrā'el.
  Fact 2.5: Israel's official Arabic name is دولة إِسْرَائِيل, transliterated Dawlat Isrāʼīl.
  Fact 2.6: Israel is situated in the Middle East.
  Fact 2.7: Israel is at the southeastern shore of the Mediterranean Sea.
  Fact 2.8: Israel is at the northern shore of the Gulf of Aqaba in the Red Sea.
  Fact 2.9: Israel shares land borders with Lebanon to the north.
  Fact 2.10: Israel shares a land border with Syria in the northeast.
  Fact 2.11: Israel shares a land border with Jordan on the east.
  Fact 2.12: Israel shares land borders with the Palestinian territories to the east and west, respectively.
  Fact 2.13: The Palestinian territories comprise the West Bank and Gaza Strip.
  Fact 2.14: The Palestinian territories are claimed by the State of Palestine.
  Fact 2.15: The Palestinian territories are partially controlled by Israel.
  Fact 2.16: Israel shares a land border with Egypt to the southwest.
  Fact 2.17: Israel contains geographically diverse features within its relatively small area.
  Fact 2.18: Israel's financial and technology center is Tel Aviv.
  Fact 2.19: Jerusalem is Israel's self-designated capital.
  Fact 2.20: Jerusalem is the most populous individual city under Israel's governmental administration.
  Fact 2.21: Israeli sovereignty over Jerusalem is internationally unrecognized.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 3.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 3.4: The Kingdom of Saudi Arabia has extensive coastlines on the Persian Gulf and the Red Sea.
  Fact 3.5: The Kingdom of Saudi Arabia's coastlines provide great leverage on shipping, especially crude oil, through the Persian Gulf and the Suez Canal.
  Fact 3.6: The Kingdom of Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 3.7: Most of the Kingdom of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.8: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.9: Because the boundaries are undefined, the exact size of the Kingdom of Saudi Arabia remains unknown.
  Fact 3.10: The Saudi government estimates the country's size at 2,217,949 square kilometres.
  Fact 3.11: Other reputable estimates place the country's size between 2,149,690 and 2,240,000 square kilometres.
  Fact 3.12: Less than 1% of the total area of the Kingdom of Saudi Arabia is suitable for cultivation.
  Fact 3.13: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.

Retrieved items:
<item 1>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 1>

<item 2>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 2>

<item 3>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 3>

<item 4>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 4>

<item 5>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 5>

<item 6>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 6>

<item 7>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 7>

<item 8>
Bering Sea
The Bering Sea is separated from the Gulf of Alaska by the Alaska Peninsula. It covers over and is bordered on the east and northeast by Alaska, on the west by
Russian Far East and the Kamchatka Peninsula, on the south by the Alaska Peninsula and the Aleutian Islands and on the far north by the Bering Strait, which
connects the Bering Sea to the Arctic Ocean's Chukchi Sea. Bristol Bay is the portion of the Bering Sea which separates the Alaska Peninsula from mainland
Alaska. The Bering Sea is named for Vitus Bering, a Danish navigator in Russian service, who in 1728 was the first European to systematically explore it,
sailing from the Pacific Ocean northward to the Arctic Ocean.
</item 8>

<item 9>
Iran
Iran has an area of 1,648,195 km2 (636,372 sq mi). Iran lies between latitudes 24° and 40° N, and longitudes 44° and 64° E. Its borders are with Azerbaijan (611
km or 380 mi, with Azerbaijan-Naxcivan exclave, 179 km or 111 mi) and Armenia (35 km or 22 mi) to the north-west; the Caspian Sea to the north; Turkmenistan
(992 km or 616 mi) to the north-east; Pakistan (909 km or 565 mi) and Afghanistan (936 km or 582 mi) to the east; Turkey (499 km or 310 mi) and Iraq (1,458 km
or 906 mi) to the west; and finally the waters of the Persian Gulf and the Gulf of Oman to the south.
</item 9>

<item 10>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 10>

<item 11>
Iran
Iran (/aɪˈræn/ or i/ɪˈrɑːn/; Persian: Irān – ایران‎‎ [ʔiːˈɾɒːn] ( listen)), also known as Persia (/ˈpɜːrʒə/ or /ˈpɜːrʃə/), officially the Islamic Republic of
Iran (جمهوری اسلامی ایران – Jomhuri ye Eslāmi ye Irān [d͡ʒomhuːˌɾije eslɒːˌmije ʔiːˈɾɒːn]), is a sovereign state in Western Asia. It is bordered to the
northwest by Armenia, the de facto Nagorno-Karabakh Republic, and Azerbaijan; to the north by Kazakhstan and Russia across the Caspian Sea; to the northeast by
Turkmenistan; to the east by Afghanistan and Pakistan; to the south by the Persian Gulf and the Gulf of Oman; and to the west by Turkey and Iraq.
</item 11>

<item 12>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 12>

<item 13>
Partition of the Ottoman Empire
On the Arabian Peninsula, the Arabs were able to establish a number of independent states. In 1916 Hussein bin Ali, Sharif of Mecca, established the Kingdom of
Hejaz, while the Emirate of Riyadh was transformed into the Sultanate of Nejd. In 1926 the Kingdom of Nejd and Hejaz was formed, which in 1932 became the
kingdom of Saudi Arabia. The Mutawakkilite Kingdom of Yemen became independent in 1918, while the Arab States of the Persian Gulf became de facto British
protectorates, with some internal autonomy.
</item 13>

<item 14>
Shamal (wind)
A shamal (, 'north') is a northwesterly wind blowing over Iraq and the Persian Gulf states (including Saudi Arabia and Kuwait), often strong during the day, but
decreasing at night. This weather effect occurs anywhere from once to several times a year, mostly in summer but sometimes in winter. The resulting wind
typically creates large sandstorms that impact Iraq, most sand having been picked up from Jordan and Syria.
</item 14>

<item 15>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 15>

<item 16>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 16>

<item 17>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 17>

<item 18>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 18>

<item 19>
Sar-El
The association was founded in spring 1983 by Yehuda Meir Indor and Cantors. Aharon Davidi, an Israeli general, was invited to be the first director of the
organisation. Most of the volunteers arrived in Israel as part of the organization from the United States and from France. Volunteers are employed in a few
weeks the IDF workshops – usually related jobs in maintenance and Logistics. Most volunteers from the US come in groups organized by a US-based non-profit
organization Volunteers for Israel. However, Sar-El had 881 volunteers from the United States in 2015.
</item 19>

<item 20>
Geography of Saudi Arabia
The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen.
Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The
kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly
two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size
of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and
2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the
towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
</item 20>
=== END ITEM id=c1037550d01e19d7 ===
