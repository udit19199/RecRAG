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

=== ITEM id=9fe4b90476718faf ===
Gold sentences and facts:
Sentence 0: Lostock Dam is a minor rockfill and clay core embankment dam with a concrete lined, flip bucket spillway across the Paterson River upstream of the village of East Gresford in the Hunter region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply and conservation. Mini hydro-power facilities were retrofitted in 2010. The impounded reservoir is also called Lostock Dam.
  Fact 0.0: Lostock Dam is a minor rockfill and clay core embankment dam.
  Fact 0.1: Lostock Dam has a concrete lined, flip bucket spillway across the Paterson River.
  Fact 0.2: Lostock Dam is located upstream of the village of East Gresford.
  Fact 0.3: Lostock Dam is in the Hunter region of New South Wales, Australia.
  Fact 0.4: The purpose of Lostock Dam includes flood mitigation.
  Fact 0.5: The purpose of Lostock Dam includes irrigation.
  Fact 0.6: The purpose of Lostock Dam includes water supply.
  Fact 0.7: The purpose of Lostock Dam includes conservation.
  Fact 0.8: Mini hydro-power facilities were retrofitted to Lostock Dam in 2010.
  Fact 0.9: The impounded reservoir is also called Lostock Dam.
Sentence 1: Paterson River, a perennial river that is part of the Hunter River catchment, is located in the Hunter and Mid North Coast regions of New South Wales, Australia.
  Fact 1.0: Paterson River is a perennial river.
  Fact 1.1: Paterson River is part of the Hunter River catchment.
  Fact 1.2: Paterson River is located in the Hunter and Mid North Coast regions of New South Wales, Australia.

Retrieved items:
<item 1>
Jolly Jack Creek
Jolly Jack Creek is a creek located in British Columbia. The creek flows south into Boundary Creek. This creek was named after local prospector Jolly Jack
Thornton who was the second white settler in the district. This creek is also called "Jolly Creek".
</item 1>

<item 2>
West Branch Run
West Branch Run (also known as West Branch Little Fishing Creek ) is a tributary of Little Fishing Creek in Lycoming County and Columbia County, in
Pennsylvania, in the United States. It is approximately long and flows through Jordan Township, Lycoming County and . The area of the stream's watershed is .
The stream's only named tributary is Shingle Run. West Branch Run flows through a valley known as California Hollow, which is listed as a "locally significant
site" on the Columbia County Natural Areas Inventory. The Shoemaker Covered Bridge also crosses the stream, as does at least one other bridge in Lycoming
County.
</item 2>

<item 3>
Dark Run
Dark Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through Union Township.
The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class D Wild Trout Waters. Eight species of
fish inhabit the stream. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the main soil is the Leck Kill soil. The stream
has several unnamed tributaries.
</item 3>

<item 4>
List of tributaries of Catawissa Creek
Catawissa Creek is a long creek flowing into the Susquehanna River with 26 named tributaries, of which 19 are direct tributaries. The creek flows through
Luzerne, Schuylkill, and Columbia counties in Pennsylvania. The two shortest tributaries are approximately long, while the longest is about in length. The
tributaries include seventeen runs, six creeks, and three hollows (unnamed streams named after named valleys that they flow through). By length, the five
largest tributaries of Catawissa Creek are Little Catawissa Creek, Tomhicken Creek, Scotch Run, Beaver Run, and Messers Run. By watershed area, the five largest
tributaries are Tomhicken Creek, Little Catawissa Creek, Beaver Run, Scotch Run, and Messers Run.
</item 4>

<item 5>
Swift River (Teslin Lake)
The Swift River is a river that begins in Yukon Territory and flows southwest into British Columbia to its mouth at the east side of Teslin Lake on the Teslin
River system. The river drains the uppermost portion of the Cassiar Mountains and in its lower reaches traverses the Nisutlin Plateau, which lies along the east
side of Teslin Lake north of the mouth of the Jennings River, which is to the south of the Swift.
</item 5>

<item 6>
Lake District
It is located entirely within the county of Cumbria, and all the land in England higher than 3,000 feet (910 m) above sea level lies within the National Park,
including Scafell Pike, the highest mountain in England. It also contains the deepest and longest bodies of water in England, respectively Wast Water and
Windermere.
</item 6>

<item 7>
Davis Island Lock and Dam Site
It is now owned by the West View Water Authority and is used primarily to pump water from the Ohio River, which then goes on to be purified and is used by the
surrounding communities for drinking.
</item 7>

<item 8>
Parramatta River
The Parramatta River is an intermediate tide dominated, drowned valley estuary located in Sydney, New South Wales, Australia. With an average depth of , the
Parramatta River is the main tributary of Sydney Harbour, a branch of Port Jackson. Secondary tributaries include the smaller Lane Cove and Duck rivers.
</item 8>

<item 9>
Eden Creek
The Eden Creek, a perennial stream of the Richmond River catchment, is located in Northern Rivers region in the state of New South Wales, Australia.
</item 9>

<item 10>
Hammersley Fork
Hammersley Fork (also known as Hammersley Fork Creek) is a tributary of Kettle Creek in Potter County and Clinton County, Pennsylvania, in the United States. It
is approximately long and flows through Warton Township in Potter County and Leidy Township in Clinton County. The watershed of the stream has an area of . The
main rock formation in the watershed is the Pottsville Formation. A number of bridges cross the stream.
</item 10>

<item 11>
Santiago Dam
Santiago Dam (also known as Santiago Creek Dam) is an earth/rockfill dam across Santiago Creek in Orange County, in the U.S. state of California, forming Irvine
Lake. The earth dam and its reservoir serve for flood control and recreational purposes. It lies upstream (southeast) from the city of Orange and north of
Irvine. Irvine Lake is the largest body of fresh water entirely in Orange County.
</item 11>

<item 12>
Black Creek (Toronto)
Black Creek is a river in the Golden Horseshoe region of Ontario, Canada. It flows from the city of Vaughan in Regional Municipality of York to the Humber River
in Toronto. Black Creek is smaller than most of the waterways in the Greater Toronto Area.
</item 12>

<item 13>
Wolli Creek
Wolli Creek () is an urban watercourse of the Cooks River catchment located in the southern suburbs of Sydney, in New South Wales, Australia.
</item 13>

<item 14>
Kensington Canal
The Kensington Canal was a canal, about two miles long, opened in 1828 in London from the River Thames on the parish boundary between Chelsea and Fulham, along
the line of Counter's Creek, to a basin near Warwick Road in Kensington. It had one lock near the Kensington Basin and wharves on the Fulham side, south of
Lillie bridge. It was not commercially successful, and was purchased by a railway company, which laid a line along the route of the canal on the Fulham side. A
second railway line followed in the filled-in littoral of the canal, thus one became London Underground's Wimbledon branch and the other, the West London Line.
</item 14>

<item 15>
List of crossings of the Kiskiminetas River
This is a complete list of bridges and dams that span the Kiskiminetas River from its confluence at the Conemaugh River and Loyalhanna Creek to its mouth at the
Allegheny River.
</item 15>

<item 16>
Plymouth
Plymouth lies between the River Plym to the east and the River Tamar to the west; both rivers flow into the natural harbour of Plymouth Sound. Since 1967, the
unitary authority of Plymouth has included the, once independent, towns of Plympton and Plymstock which lie along the east of the River Plym. The River Tamar
forms the county boundary between Devon and Cornwall and its estuary forms the Hamoaze on which is sited Devonport Dockyard.
</item 16>

<item 17>
Wallingat River
Wallingat River, a watercourse of the Mid-Coast Council system, is located in the Mid North Coast district of New South Wales, Australia.
</item 17>

<item 18>
Cold Brook Dam
Cold Brook Dam is a dam in Fall River County, South Dakota in the southwestern part of the state, south of the Black Hills.
</item 18>

<item 19>
Poe Dam
Poe Dam is a concrete gravity hydroelectric diversion dam on the North Fork Feather River, about north of Lake Oroville in Butte County, California in the
United States. Completed in 1959, the dam is the lowermost component of the Pacific Gas and Electric Company's Feather River Canyon Power Project, a system of
10 hydroelectric stations along the North Fork. The dam is high and long, with water flows controlled by four radial gates.
</item 19>

<item 20>
Holden (Verran)
Holden is a lake in the municipality of Verran in Trøndelag county, Norway. It is located about west of the village of Malm and about north of the village of
Follafoss. The lake has a dam on the southern end to control the water for hydroelectric power. The lake flows out into the Follaelva river which flows into the
Trondheimsfjord at the village of Follafoss.
</item 20>

<item 21>
Dolores River Canyon
The Dolores River Canyon is located in southwestern Colorado, USA, west of the town of Naturita and north of the town of Dove Creek.
</item 21>

<item 22>
South Channel
South Channel is a small channel in the United States located in Massachusetts Bay near Boston, Massachusetts. It runs alongside Devils Back and Aldridge Ledge
from northeast of Ram Head to the western coast of Commissioners Ledge.
</item 22>

<item 23>
Lost Seal Stream
Lost Seal Stream () is a glacial meltwater stream, long, draining from the west margin of Commonwealth Glacier into the northeast end of Lake Fryxell, in Taylor
Valley, Victoria Land, Antarctica. The name was suggested by Diane McKnight, leader of a United States Geological Survey team that studied the hydrology of
streams flowing into Lake Fryxell in several seasons, 1987–94, and commemorates the encounter with a living Weddell seal. The seal wandered into the area north
of Lake Fryxell during November 1990 and was evacuated by helicopter to New Harbour after it entered the camp area. A mummified seal is prominent at the mouth
of the stream.
</item 23>

<item 24>
Oxley River
Oxley River, a perennial river of the Tweed River catchment, is located in the Northern Rivers region of New South Wales, Australia.
</item 24>

<item 25>
Oklahoma City
The city is roughly bisected by the North Canadian River (recently renamed the Oklahoma River inside city limits). The North Canadian once had sufficient flow
to flood every year, wreaking destruction on surrounding areas, including the central business district and the original Oklahoma City Zoo. In the 1940s, a dam
was built on the river to manage the flood control and reduced its level. In the 1990s, as part of the citywide revitalization project known as MAPS, the city
built a series of low-water dams, returning water to the portion of the river flowing near downtown. The city has three large lakes: Lake Hefner and Lake
Overholser, in the northwestern quarter of the city; and the largest, Lake Stanley Draper, in the sparsely populated far southeast portion of the city.
</item 25>

<item 26>
Tijuana River
The Arroyo de las Palmas, the main tributary of the Tijuana River, flows out of the mountains to the east into the reservoir behind the Abelardo L. Rodríguez
Dam. Downstream from the Rodríguez Dam, water flows through Tijuana in a concrete channel to the international border; there it continues west through the
Tijuana River Valley for a distance of about nine miles to the estuary and then to the Pacific Ocean.
</item 26>

<item 27>
Crooked Run (Catawissa Creek tributary)
Crooked Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North Union
Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. However,
it is impaired by atmospheric deposition. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pocono Formation and the main
soils are the Leck Kill soil and the Hazleton soil.
</item 27>

<item 28>
Cedar Creek (Dix River tributary)
Cedar Creek, located in Lincoln County in south-central Kentucky, USA, is an tributary to the Dix River. Via the Dix, Kentucky and Ohio rivers, it is part of
the Mississippi River watershed. In 2002, a section of Cedar Creek was impounded to form Cedar Creek Lake.
</item 28>

<item 29>
Visherka River
Visherka River () is a river in Perm Krai, Russia, a right tributary of the Kolva River. It is long, and its drainage basin covers . It flows out of lake
Chusovskoe in the north of the Cherdynsky District near its border with the Komi Republic. Its mouth is upstream of the uninhabited village of Bogatyryovo, from
the mouth of the Kolva River. Its most significant tributaries are:
</item 29>

<item 30>
Tallebudgera Creek Dam
The Tallebudgera Creek Dam, or colloquially Tally Dam, is a decommissioned embankment dam across the upper reaches of the Tallebudgera Creek, located in the
South East region of Queensland, Australia. The initial purpose of the dam from its establishment until its decommissioning during the 1970s was for the supply
of potable water to the Gold Coast region. There is no public access to the dam.
</item 30>

<item 31>
Storavatnet
Storavatnet is a lake just southwest of the village of Loddefjord in Bergen, Hordaland county, Norway. The long lake is located in the borough of Laksevåg, west
of the city center of Bergen.
</item 31>

<item 32>
Frozen Run
Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township.
The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of
the watershed are impaired due to siltation. The stream has several unnamed tributaries.
</item 32>

<item 33>
Silver Lake (Harrisville, New Hampshire)
Silver Lake is a water body located in Cheshire County in southwestern New Hampshire, United States, in the towns of Harrisville and Nelson. Water from Silver
Lake flows via Minnewawa Brook and The Branch to the Ashuelot River, a tributary of the Connecticut River.
</item 33>

<item 34>
Contoocook Lake
Contoocook Lake () is a water body located in Cheshire County in southwestern New Hampshire, United States, in the towns of Jaffrey and Rindge. The lake, along
with Pool Pond, forms the headwaters of the Contoocook River, which flows north to the Merrimack River in Penacook, New Hampshire.
</item 34>

<item 35>
J. Percy Priest Dam
J. Percy Priest Dam is a dam in north central Tennessee at river mile 6.8 of the Stones River, a tributary of the Cumberland. It is located about ten miles
(16 km) east of downtown Nashville. The reservoir behind the dam is Percy Priest Lake. It is one of four major flood control reservoirs for the Cumberland; the
others being Wolf Creek Dam, Dale Hollow Dam, and Center Hill Dam.
</item 35>

<item 36>
Barguelonne
The Barguelonne () is a long river in the Lot, Tarn-et-Garonne and Lot-et-Garonne "départements", southwestern France. Its source is near Terry, a hamlet in
Pern. It flows generally southwest. It is a right tributary of the Garonne into which it flows between Golfech and Lamagistère.
</item 36>

<item 37>
Little Yoho River
The Little Yoho River is a short river in British Columbia that flows east from Kiwetinok Lake, which is the highest named lake in Canada, and into the Yoho
River about upstream from the mouth of the creek that Takakkaw Falls is on. It is probably best known for Laughing Falls, an impressive plunge just above the
river’s mouth that is seen on the way to Twin Falls.
</item 37>

<item 38>
Clearwater River (Quebec)
The Clearwater River (in French: Rivière à l'Eau Claire) is a river flowing on the east shore of Lake Guillaume-Delisle (formerly designated "Richmond Gulf"),
which empties into the Hudson Bay. The "Clearwater River" is located in Nunavik, in the west of the Labrador peninsula, in the administrative region of
Nord-du-Québec, in Quebec, in Canada. This river drains Clearwater Lake into Lac Guillaume-Delisle.
</item 38>

<item 39>
Navacerrada Dam
Navacerrada Dam is a reservoir at Navacerrada in the Community of Madrid, Spain. At an elevation of 1200 m, its maximum surface area is .
</item 39>

<item 40>
Southampton
The River Test runs along the western border of the city, separating it from the New Forest. There are bridges over the Test from Southampton, including the
road and rail bridges at Redbridge in the south and the M27 motorway to the north. The River Itchen runs through the middle of the city and is bridged in
several places. The northernmost bridge, and the first to be built, is at Mansbridge, where the A27 road crosses the Itchen. The original bridge is closed to
road traffic, but is still standing and open to pedestrians and cyclists. The river is bridged again at Swaythling, where Woodmill Bridge separates the tidal
and non tidal sections of the river. Further south is Cobden Bridge which is notable as it was opened as a free bridge (it was originally named the Cobden Free
Bridge), and was never a toll bridge. Downstream of the Cobden Bridge is the Northam Railway Bridge, then the Northam Road Bridge, which was the first major
pre-stressed concrete bridge to be constructed in the United Kingdom. The southernmost, and newest, bridge on the Itchen is the Itchen Bridge, which is a toll
bridge.
</item 40>

<item 41>
Doubtful Creek
Doubtful Creek, formerly known as Doubtful River, a watercourse that is part of the Murrumbidgee catchment within the Murray–Darling basin, is located in the
Snowy Mountains district of New South Wales, Australia.
</item 41>

<item 42>
Little Crooked Run
Little Crooked Run is a tributary of Tomhicken Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North
Union Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. The
main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pottsville Formation and the main soil is the Hazleton soil.
</item 42>

<item 43>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 43>

<item 44>
Black Lake (Michigan)
Black Lake is located in Cheboygan and Presque Isle counties in northern Michigan, United States. With a surface area of , it is the seventh largest inland lake
in Michigan. The largest body of water in the Black River watershed, it drains through the Lower Black and Cheboygan rivers into Lake Huron. Black Lake is a
summer destination for many families from the suburban Detroit area and from other nearby states as well as residents of the neighboring town of Onaway.
</item 44>

<item 45>
Coxs Creek (Belfield, New South Wales)
Coxs Creek, a watercourse of the Cooks River catchment, is located in the Inner West of Sydney, in New South Wales, Australia.
</item 45>

<item 46>
Holmeswood
Holmeswood is a small agricultural village in West Lancashire, in the north-west of England. It lies just north of the Martin Mere Wetland Centre and to the
south of North Meols about six miles east of the Irish Sea coast at Southport.
</item 46>

<item 47>
Wysox Creek
Wysox Creek is a tributary of the Susquehanna River in Bradford County, Pennsylvania, in the United States. It is approximately long and flows through Windham
Township, Orwell Township, Rome Township, and Wysox Township. It is possible to canoe on part of the creek's length.
</item 47>

<item 48>
Mzingwane River
The Mzingwane River, formerly known Umzingwane River as or Umzingwani River is a major left-bank tributary of the Limpopo River in Zimbabwe. It rises near Fort
Usher, Matobo District, south of Bulawayo and flows into the Limpopo River near Beitbridge, downstream of the mouth of the Shashe River and upstream of the
mouth of the Bubye River.
</item 48>

<item 49>
Tarka River
The Tarka River is a river in the Eastern Cape, South Africa. Along with the Baviaans River, Grootbrak River and Kat River it is a major eastern tributary of
the Great Fish River. The Lake Arthur Dam and the Kommandodrif Dam are located in this river. The latter is included in the Commando Drift Nature Reserve.
</item 49>

<item 50>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 50>

<item 51>
Loimijoki
The river Loimijoki is a river in Finland and the longest tributary of the river Kokemäenjoki. The river originates at the lake Pyhäjärvi in Tammela and joins
the river Kokemäenjoki in Huittinen. There is a difference in elevation between the source and the mouth of the river, which is long. The river drains a
catchment area of . The river has several dams at Forssa, Jokioinen and Loimaa.
</item 51>

<item 52>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 52>

<item 53>
Store Lungegårdsvannet
Store Lungegårdsvannet is a bay located in the city and municipality of Bergen in Hordaland county, Norway. The bay separates the city centre, located in the
borough of Bergenhus, from the southern boroughs of the city, Årstad, Fana, and Ytrebygda. The bay is situated at the end of the Puddefjorden.
</item 53>

<item 54>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 54>

<item 55>
Navigation Road station
Navigation Road is a station that serves both Northern and Manchester Metrolink located in the east of Altrincham, in Greater Manchester, England. It consists
of a Northern-operated heavy rail station on the Mid-Cheshire Line, and an adjoining light rail stop on the Altrincham Line of Greater Manchester's Metrolink
network. The original heavy rail element of the station was opened by the Manchester, South Junction and Altrincham Railway in 1931, and the Metrolink element
opened in 1992. A level crossing operates at the southern end of the station.
</item 55>

<item 56>
Darling Mills Creek
The Darling Mills Creek, an urban watercourse that is part of the Parramatta River catchment, is located in Greater Western Sydney, New South Wales, Australia.
</item 56>

<item 57>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 57>

<item 58>
Duncan Lake (British Columbia)
Duncan Lake is a man-made reservoir lake in the Kootenay region of British Columbia, Canada, formed by Duncan Dam and about 45 km in length. It is fed by the
Duncan River, which forms part of the boundary between the Selkirk Mountains to the west and the Purcell Mountains to the east. Below Duncan Dam is the head of
Kootenay Lake.
</item 58>

<item 59>
Hocking River
The Hocking River (formerly the Hockhocking River) is a right tributary of the Ohio River in southeastern Ohio in the United States.
</item 59>

<item 60>
Gaskins Run
Gaskins Run is a tributary of the Susquehanna River in Montour County and Northumberland County, in Pennsylvania, in the United States. It is approximately long
and flows through Liberty Township, Montour County, Mahoning Township, Montour County. The watershed of the stream has an area of . At least one bridge crosses
the stream. It is considered to be both a Coldwater Fishery and a Migratory Fishery.
</item 60>

<item 61>
Våvatnet
Våvatnet is a lake on the border of the municipalities of Snillfjord and Orkdal in Trøndelag county, Norway. The lake was dammed in 1910 and is used as the main
reservoir for the municipality of Orkdal. The water flows into the lake Songsjøen and then into the lake Gagnåsvatnet.
</item 61>

<item 62>
Powwow Pond
Powwow Pond is a water body in Rockingham County in southeastern New Hampshire, United States. The outlet of the pond is located in the town of East Kingston,
but most of the lake lies in the town of Kingston. The Powwow River, the outlet of the pond, flows to the Merrimack River in Amesbury, Massachusetts.
</item 62>

<item 63>
Staaten River
The river rises of the western slopes of the Great Dividing Range approximately west of Cairns. The river flows generally northwest to the Staaten River
National Park and then west, joined by eleven minor tributaries before reaching its mouth and emptying into the Gulf of Carpentaria. From source to mouth the
river's waters overflow into intertwining lagoons that create an enormous wetland sanctuary for a vast array of unique wildlife and plants. When the rains of
the wet season cease, the Staaten River retreats from the floodplains and wetlands and becomes little more than a thread trickling down wide sand banks and a
string of important lagoon refuges. The river descends over its course.
</item 63>

<item 64>
Rixton Clay Pits
Rixton Clay Pits (also known as Rixton Claypits) is a former clay extraction site in Rixton, near Hollins Green, Warrington, England. Formerly farmland, boulder
clay extraction started in the 1920s for brick making in the adjacent brickworks, and ceased in 1965 - since when it has been allowed to return to nature. It is
now an area of ponds, scrub, woodland and damp grassland. It is owned and managed by Warrington Borough Council as a local amenity.
</item 64>

<item 65>
Lambly Creek
Lambly Creek is located in the Okanagan region of British Columbia. The creek flows into Okanagan Lake from the west across from Kelowna. Lambly Creek is also
known as Bear Creek. In 1876, gold was discovered in the Creek. The creek was mined for gold. Gold Nuggets with a $5 value have been recovered from the creek.
</item 65>

<item 66>
Boomi River
The Boomi River, an anabranch of the Barwon River and part of the Macintyre catchment within the Murray–Darling basin, is located in the north–western slopes
region of New South Wales, flowing downstream into the South Downs region of Queensland, Australia.
</item 66>

<item 67>
Shannon Brook
The Shannon Brook, a perennial stream of the Richmond River catchment, is located in Northern Rivers region in the state of New South Wales, Australia.
</item 67>

<item 68>
Devil Hole Run
Devil Hole Run (also known as Devil's Hole Run) is a tributary of Little Fishing Creek in Columbia County, Pennsylvania, in the United States. It is
approximately long and flows through Pine Township. The stream is mostly surrounded by forested land and it is part of a Locally Significant Area listed on the
Columbia County Natural Areas Inventory. It has a single named tributary. Plantlife common in the vicinity of the stream include hemlock trees. Trout inhabit
the stream itself.
</item 68>

<item 69>
Huntington Lake
Huntington Lake is a reservoir in Fresno County, California on Big Creek, located in the Sierra Nevada at an elevation of 2,120 meters (6955 ft). Several
smaller streams also flow into the lake and it receives additional water from the underground tunnels of Southern California Edison's Big Creek hydroelectric
project. Water from the lake flows into Big Creek, but some is diverted by underground tunnels to the Eastwood Powerhouse, which discharges into Shaver Lake.
</item 69>

<item 70>
Found Drowned
Found Drowned is an oil painting by George Frederic Watts, c. 1850, inspired by Thomas Hood's 1844 poem "The Bridge of Sighs".
</item 70>

<item 71>
Reconquista River
The Reconquista River (Spanish, Río Reconquista) is a small river in the province of Buenos Aires, Argentina. Together with the Riachuelo, it is one of the most
contaminated watercourses in the country.
</item 71>

<item 72>
Enloe Dam and Powerplant
The Enloe Dam, also known as the Similkameen Dam, and its powerplant are located on the Similkameen River about west-northwest of Oroville, Washington. Located
just above Similkameen (Coyote) Falls, the concrete arch-gravity dam stands about high, with a crest length of about , built between 1916 and 1923. The dam was
named after the president of the Okanogan Valley Power Company, Eugene Enloe. The dam was operated to generate power at its powerplant, located about downstream
from the dam. Lacking fish ladders, Enloe Dam blocks fish passage and completely extirpated anadromous fish migration into the upper reaches of the Similkameen
River and its tributaries in Canada.
</item 72>

<item 73>
Lostock Dam
Lostock Dam is a minor rockfill and clay core embankment dam with a concrete lined, flip bucket spillway across the Paterson River upstream of the village of
East Gresford in the Hunter region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply and conservation. Mini
hydro-power facilities were retrofitted in 2010. The impounded reservoir is also called Lostock Dam.
</item 73>

<item 74>
Coles Creek (Pennsylvania)
Coles Creek (also known as Cole's Creek) is a tributary of Fishing Creek, in Columbia County, Pennsylvania and Sullivan County, Pennsylvania, in the United
States. It is long and is the first named tributary of Fishing Creek downstream of where East Branch Fishing Creek and West Branch Fishing Creek meet to form
Fishing Creek. The creek is on the edge of Columbia County and parts of its watershed are in Luzerne County.
</item 74>

<item 75>
Wallagaraugh River
The Wallagaraugh River is a perennial river of the Genoa River catchment, with its headwaters located in the South Coast region of New South Wales and its lower
reaches located in the East Gippsland region of Victoria, Australia.
</item 75>

<item 76>
Murrah River
Formed by the confluence of the Mumbulla Creek and Dry River, approximately southeast by south of Quaama, the Murrah River flows generally east, before flowing
into Murrah Lagoon and reaching its mouth into the Tasman Sea of the South Pacific Ocean north of Murrah Beach. The length of the course of the river varies
between and .
</item 76>

<item 77>
Lancaster Crossing
Lancaster Crossing, also known as Indian Ford, Pecos Crossing, Solomon's Ford, Crossing of the Pecos, Crossing Rio Pecos, Ferry of the Pecos, and Ford Canyon
Crossing, is an historic ford and ferry on the Pecos River, between Crockett County and Pecos County just southeast of Sheffield, Texas. Named after nearby Fort
Lancaster, it is one of the few natural fords on the Pecos River, otherwise known for its steep banks that made crossing difficult.
</item 77>

<item 78>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 78>

<item 79>
Little Muncy Creek
Little Muncy Creek is the major tributary of Muncy Creek in Lycoming and Sullivan Counties, Pennsylvania, United States. Via Muncy Creek and the West Branch
Susquehanna River, it is part of the Susquehanna River drainage basin and waters from it flow ultimately into the Chesapeake Bay.
</item 79>

<item 80>
Lansdowne River
Lansdowne River, a watercourse of the Manning River catchment, is located in the Mid North Coast district of New South Wales, Australia.
</item 80>

<item 81>
Hartford Bridge, Cheshire
The Hartford Bridge, or Blue Bridge, is a single-span road bridge crossing the River Weaver at Hartford, Cheshire in England. The bridge is located on the A556
as part of the Northwich bypass.
</item 81>

<item 82>
Lake District
The Lake District, also known as the Lakes or Lakeland, is a mountainous region in North West England. A popular holiday destination, it is famous for its
lakes, forests and mountains (or fells) and its associations with the early 19th century writings of William Wordsworth and the other Lake Poets, Beatrix
Potter, and John Ruskin. A National Park was established in 1951 and, following a minor extension in 2016, now covers an area of approximately 2,362 square
kilometres. It was designated as a UNESCO World Heritage Site in 2017.
</item 82>

<item 83>
Taggerty River
The Taggerty River, a minor inland perennial river of the Goulburn Broken catchment, part of the Murray-Darling basin, is located in the lower South Eastern
Highlands bioregion and Northern Country/North Central regions of the Australian state of Victoria. The headwaters of the Taggerty River rise on the
northwestern slopes of the Yarra Ranges, below Lake Mountain and descend to flow into the Steavenson River near .
</item 83>

<item 84>
Lake Manzala
Lake Manzala ( "baḥīrat manzala"), also Manzaleh, is a brackish lake, sometimes called a lagoon, in northeastern Egypt on the Nile Delta near Port Said and a
few miles from the ancient ruins at Tanis. It is the largest of the northern deltaic lakes of Egypt. As of 2008 it is 47 km long and 30 km wide.
</item 84>

<item 85>
Defot Creek
Defot Creek is a creek located in the Stikine Region of British Columbia. The creek is a tributary of the west fork of the Canyon River. Defot Creek is located
north west of Dease Lake. The creek came to prominence when John Defot discovered gold there in 1878. Two hundred miners moved into the region and created a
camp called Defot. Defot was mined using wing damming and sluicing. By 1880 fewer than 40 miners remained at the creek as the gold supply dwindled.
</item 85>

<item 86>
Lake District
The Lake District is located entirely within the county of Cumbria. All the land in England higher than 3,000 feet (914 m) above sea level lies within the
National Park, including Scafell Pike, the highest mountain in England. It also contains the deepest and longest bodies of water in England, Wast Water and
Windermere.
</item 86>

<item 87>
Dolores River
The Dolores River is a tributary of the Colorado River, approximately long, in the U.S. states of Colorado and Utah. The river drains a rugged and arid region
of the Colorado Plateau west of the San Juan Mountains. Its name derives from the Spanish "El Rio de Nuestra Señora de Dolores", River of Our Lady of Sorrows.
The river was explored and possibly named by Juan Maria Antonio Rivera during a 1765 expedition from Santa Fe.
</item 87>

<item 88>
Walker Pond
Walker Pond is a body of water in Sturbridge, Massachusetts, situated off Route 49 on the way to Wells State Park.
</item 88>

<item 89>
Toongabbie Creek
Toongabbie Creek, an urban watercourse that is part of the Parramatta River catchment, is located in Greater Western Sydney, New South Wales, Australia.
</item 89>

<item 90>
Barcoongere River
Barcoongere River, a watercourse of the Wooli Wooli River catchment, is located in the Northern Rivers region of New South Wales, Australia.
</item 90>

<item 91>
Lam Takhong Dam
The Lam Takhong Dam (; ) is an embankment dam on the Lam Takhong River between Pak Chong District and Sikhio District in Nakhon Ratchasima Province, Thailand.
The dam was originally constructed in 1974 for the purposes of irrigation and water supply but after 2002, its water storage also serves as the lower reservoir
for the Lam Takhong pumped storage power plant, Thailand's first power plant of that type.
</item 91>

<item 92>
Little Muncy Creek
Little Muncy Creek has its source in Davidson Township in Sullivan County, then flows south in Jordan Township in Lycoming County. It then flows west into
Franklin Township and the village of Lairdsville, running parallel to Pennsylvania Route 118 here. Further west it enters Moreland Township and passes the
village of Opp, before entering Muncy Creek Township, where it flows into Muncy Creek just west of the village of Clarkstown. Other streams feeding Little Muncy
Creek include Marsh Run, Beaver Run, Laurel Run, Big Run, German Run, and Little Indian Run.
</item 92>

<item 93>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 93>

<item 94>
Vatsvatnet
Vatsvatnet is a lake in the municipality of Vindafjord in Rogaland county, Norway. The lake lies south of the European route E134 highway and north of the
village of Vats. The long, narrow lake is long, and has a maximum width of . The primary outflow of the lake is the river Åmselva which flows south into the
Vatsfjorden.
</item 94>

<item 95>
Little River (Wingecarribee)
The Little River, a watercourse that is part of the Hawkesbury-Nepean catchment, is located in the Southern Highlands region of New South Wales, Australia.
</item 95>

<item 96>
Chaffey Dam
Chaffey Dam is a minor ungated rock fill with clay core embankment dam with an uncontrolled "morning glory" spillway across the Peel River, located upstream of
the city of Tamworth, in the New England region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply, and water
conservation.
</item 96>

<item 97>
Silver Lake (Madison, New Hampshire)
Silver Lake is a water body located in Carroll County in eastern New Hampshire, United States, in the town of Madison. The village of Silver Lake within Madison
lies at the north end of the lake. Water from Silver Lake flows via the West Branch, through the Ossipee Pine Barrens to Ossipee Lake and ultimately to the Saco
River in Maine.
</item 97>

<item 98>
Blaxland Creek
Blaxland Creek rises in the western suburbs of Sydney, about east south-east of and flows generally north by east, and then north-east by east before reaching
its confluence with South Creek, in the suburb of . The creek has a course of approximately .
</item 98>

<item 99>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 99>

<item 100>
Jolly Jack's Lost Mine
Jolly Jack's Lost Mine is a legend about a hidden placer mine supposed to be located in the Boundary Country of British Columbia. The mine has been written
about by local historians and various magazines. Many have searched for the lost placer mine of Jolly Jack. It is a local legend in the Boundary Country.
</item 100>
=== END ITEM id=9fe4b90476718faf ===
