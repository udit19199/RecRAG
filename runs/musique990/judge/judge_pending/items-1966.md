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

=== ITEM id=bf70d1dad8d02ccb ===
Gold sentences and facts:
Sentence 0: The R359 is a regional route in the Northern Cape province of South Africa that runs along the south bank of the Orange River from Augrabies Falls through Augrabies and Kakamas to Upington.
  Fact 0.0: The R359 is a regional route in the Northern Cape province of South Africa.
  Fact 0.1: The R359 runs along the south bank of the Orange River.
  Fact 0.2: The R359 runs from Augrabies Falls through Augrabies and Kakamas to Upington.
Sentence 1: Orange Gariep, Oranje, Senqu River Sunset over the Orange River near Upington in the Northern Cape Countries Lesotho, South Africa, Namibia Tributaries - right Caledon River, Vaal River, Fish River (Namibia) Landmarks Gariep Dam, Augrabies Falls Source Thaba Putsoa - location Maloti Mountains (Drakensberg), Lesotho - elevation 3,350 m (10,991 ft) Mouth Alexander Bay - location Atlantic Ocean Length 2,200 km (1,367 mi) Basin 973,000 km (375,677 sq mi) Discharge - average 365 m / s (12,890 cu ft / s) The course and watershed of the Orange River, Caledon River and Vaal River. This map shows a conservative border for the watershed. Specifically, the Kalahari basin is excluded, as some sources say it is endorheic. Some other sources using computational methods show a basin which includes parts of Botswana (and hence of the Kalahari).
  Fact 1.0: The Orange River is also called the Gariep, Oranje, and Senqu River.
  Fact 1.1: The Orange River has a sunset view near Upington in the Northern Cape.
  Fact 1.2: The Orange River flows through Lesotho, South Africa, and Namibia.
  Fact 1.3: Right-bank tributaries of the Orange River are the Caledon River, Vaal River, and Fish River (Namibia).
  Fact 1.4: Landmarks of the Orange River include the Gariep Dam and Augrabies Falls.
  Fact 1.5: The Orange River's source is Thaba Putsoa, in the Maloti Mountains (Drakensberg), Lesotho, at an elevation of 3,350 m (10,991 ft).
  Fact 1.6: The Orange River's mouth is at Alexander Bay on the Atlantic Ocean.
  Fact 1.7: The Orange River is 2,200 km (1,367 mi) long.
  Fact 1.8: The Orange River basin is 973,000 km (375,677 sq mi).
  Fact 1.9: The Orange River's average discharge is 365 m/s (12,890 cu ft/s).
  Fact 1.10: The map shows the course and watershed of the Orange River, Caledon River and Vaal River.
  Fact 1.11: The map shows a conservative border for the watershed.
  Fact 1.12: The Kalahari basin is excluded from the map, as some sources say it is endorheic.
  Fact 1.13: Some other sources using computational methods show a basin which includes parts of Botswana, and hence of the Kalahari.

Retrieved items:
<item 1>
Beaurivage River
The Beaurivage River is a river in Quebec that flows from Thetford Mines and empties in the Chaudière River, near Saint-Romuald, Quebec. It is a body of water
mostly known for its annual canoe race beginning at Saint-Patrice-de-Beaurivage, Quebec and finishing at Saint-Gilles, Quebec.
</item 1>

<item 2>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 2>

<item 3>
Tijuana River
The Arroyo de las Palmas, the main tributary of the Tijuana River, flows out of the mountains to the east into the reservoir behind the Abelardo L. Rodríguez
Dam. Downstream from the Rodríguez Dam, water flows through Tijuana in a concrete channel to the international border; there it continues west through the
Tijuana River Valley for a distance of about nine miles to the estuary and then to the Pacific Ocean.
</item 3>

<item 4>
Ngaruroro River
The Ngaruroro is one of several rivers that helped form the alluvial Heretaunga Plains at the south end of the coast of Hawke Bay. The course of the Ngaruroro
has changed several times, originally flowing down what is now the Clive River. It changed to much of its present course in 1867 during a major flood. In 1969,
the bottom 4 km of river was diverted more directly to the coast (near Pakowhai Road) in an effort to reduce flooding. The Karamu and Clive remain as rivers,
but drain a smaller catchment.
</item 4>

<item 5>
Swampy Plain River
Swampy Plain River (and in some places Swampy Plains River), a perennial stream that is part of the Murray catchment within the Murray–Darling basin, is located
in the Snowy Mountains bioregion of New South Wales, Australia.
</item 5>

<item 6>
Taggerty River
The Taggerty River, a minor inland perennial river of the Goulburn Broken catchment, part of the Murray-Darling basin, is located in the lower South Eastern
Highlands bioregion and Northern Country/North Central regions of the Australian state of Victoria. The headwaters of the Taggerty River rise on the
northwestern slopes of the Yarra Ranges, below Lake Mountain and descend to flow into the Steavenson River near .
</item 6>

<item 7>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 7>

<item 8>
Murrah River
Formed by the confluence of the Mumbulla Creek and Dry River, approximately southeast by south of Quaama, the Murrah River flows generally east, before flowing
into Murrah Lagoon and reaching its mouth into the Tasman Sea of the South Pacific Ocean north of Murrah Beach. The length of the course of the river varies
between and .
</item 8>

<item 9>
Stone Lakes National Wildlife Refuge
The Stone Lakes National Wildlife Refuge, located south of Sacramento, California, lies within the Sacramento-San Joaquin delta, the destination of thousands of
migrating waterfowl, shorebirds, and other water birds. The refuge was established in 1994.
</item 9>

<item 10>
Tathlina Lake
Tathlina Lake is a large, shallow lake, located in the Northwest Territories, Canada. An outcropping of the Kakisa Formation occurs along the side of this lake.
</item 10>

<item 11>
Høgsenga Crags
The Høgsenga Crags () are high rock crags which form the northern extremity of Breplogen Mountain in the Mühlig-Hofmann Mountains of Queen Maud Land,
Antarctica. They were mapped from surveys and air photos by the Sixth Norwegian Antarctic Expedition (1956–60) and named Høgsenga (the high bed).
</item 11>

<item 12>
Eden Creek
The Eden Creek, a perennial stream of the Richmond River catchment, is located in Northern Rivers region in the state of New South Wales, Australia.
</item 12>

<item 13>
Thomson Islet
Thomson Islet is an island a few hundred ms east of Tern Cliffs and the Jardine River Resource Reserve Jardine River National Park in the Great Barrier Reef
Marine Park Queensland, Australia, in the Cape York Peninsula about southeast of Bamaga.
</item 13>

<item 14>
Wonnangatta River
The Wonnangatta River is a perennial river of the Mitchell River catchment, located in the Alpine and East Gippsland regions of the Australian state of
Victoria.
</item 14>

<item 15>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 15>

<item 16>
Nile
The source of the Nile is sometimes considered to be Lake Victoria, but the lake has feeder rivers of considerable size. The Kagera River, which flows into Lake
Victoria near the Tanzanian town of Bukoba, is the longest feeder, although sources do not agree on which is the longest tributary of the Kagera and hence the
most distant source of the Nile itself. It is either the Ruvyironza, which emerges in Bururi Province, Burundi, or the Nyabarongo, which flows from Nyungwe
Forest in Rwanda. The two feeder rivers meet near Rusumo Falls on the Rwanda - Tanzania border.
</item 16>

<item 17>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 17>

<item 18>
Barguelonne
The Barguelonne () is a long river in the Lot, Tarn-et-Garonne and Lot-et-Garonne "départements", southwestern France. Its source is near Terry, a hamlet in
Pern. It flows generally southwest. It is a right tributary of the Garonne into which it flows between Golfech and Lamagistère.
</item 18>

<item 19>
Water supply and sanitation in South Africa
Total annual water withdrawal was estimated at 12.5 km3 in 2000, of which about 17% was for municipal water use. In the northern parts of the country, both
surface water and groundwater resources are nearly fully developed and utilised. In the well - watered southeastern regions of the country significant
undeveloped and little - used resources exist. The Gauteng area around Johannesburg, which is very water scarce, receives water from various dams in the area
such as the Vaal Dam and imports water from the Orange River system through the Lesotho Highlands Water Project, in particular from the Katse Dam. Cape Town
receives its drinking water from an extensive system of rivers and dams, including the Berg River Dam.
</item 19>

<item 20>
Nambucca River
Nambucca River rises below Killiekrankie Mountain on the Dorrigo Plateau, part of the Great Dividing Range, and flows generally east southeast, joined by four
tributaries including Taylors Arm, before reaching its mouth at the Tasman Sea of the South Pacific Ocean, at Nambucca Heads. The river descends over its
course; adjacent to the towns of Bowraville, Macksville and Nambucca Heads.
</item 20>

<item 21>
Maria River (Australia)
Maria River, a watercourse of the Hastings River catchment, is located in the Mid North Coast region of New South Wales, Australia.
</item 21>

<item 22>
Gamkapoort Dam
Gamkapoort Dam is a gravity type dam located on the Gamka River, near Prince Albert, Western Cape, South Africa. It was established in 1969 and its primary
purpose is for flood control.
</item 22>

<item 23>
Thredbo River
The Thredbo River, a perennial river of the Snowy River catchment, is located in the Snowy Mountains region of New South Wales, Australia.
</item 23>

<item 24>
Doubtful Creek
Doubtful Creek, formerly known as Doubtful River, a watercourse that is part of the Murrumbidgee catchment within the Murray–Darling basin, is located in the
Snowy Mountains district of New South Wales, Australia.
</item 24>

<item 25>
Tarka River
The Tarka River is a river in the Eastern Cape, South Africa. Along with the Baviaans River, Grootbrak River and Kat River it is a major eastern tributary of
the Great Fish River. The Lake Arthur Dam and the Kommandodrif Dam are located in this river. The latter is included in the Commando Drift Nature Reserve.
</item 25>

<item 26>
Umchabezi River
The Umchabezi River is a tributary of the Mzingwane River in Beitbridge District and Gwanda District, Zimbabwe. The main dam on the river is Makado Dam, which
supplies water for commercial irrigation.
</item 26>

<item 27>
Lansdowne River
Lansdowne River, a watercourse of the Manning River catchment, is located in the Mid North Coast district of New South Wales, Australia.
</item 27>

<item 28>
Storavatnet
Storavatnet is a lake just southwest of the village of Loddefjord in Bergen, Hordaland county, Norway. The long lake is located in the borough of Laksevåg, west
of the city center of Bergen.
</item 28>

<item 29>
Blaxland Creek
Blaxland Creek rises in the western suburbs of Sydney, about east south-east of and flows generally north by east, and then north-east by east before reaching
its confluence with South Creek, in the suburb of . The creek has a course of approximately .
</item 29>

<item 30>
Store Lungegårdsvannet
Store Lungegårdsvannet is a bay located in the city and municipality of Bergen in Hordaland county, Norway. The bay separates the city centre, located in the
borough of Bergenhus, from the southern boroughs of the city, Årstad, Fana, and Ytrebygda. The bay is situated at the end of the Puddefjorden.
</item 30>

<item 31>
Lake Ainslie
Lake Ainslie on Cape Breton Island is the largest natural freshwater lake in Nova Scotia. The Southwest Margaree River starts at the lake and empties into the
Gulf of Saint Lawrence. The lake is approximately 20 km long and averages 5 km in width.
</item 31>

<item 32>
Nile
The Nile (Arabic: النيل‎, written as al-Nīl; pronounced as an-Nīl) is a major north-flowing river in northeastern Africa, and is the longest river in Africa and
the disputed longest river in the world (Brazilian government claims that the Amazon River is longer than the Nile). The Nile, which is about 6,650 km (4,130
mi) long, is an "international" river as its drainage basin covers eleven countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the
Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.The river
Nile has two major tributaries, the White Nile and Blue Nile. The White Nile is considered to be the headwaters and primary stream of the Nile itself. The Blue
Nile, however, is the source of most of the water and silt. The White Nile is longer and rises in the Great Lakes region of central Africa, with the most
distant source still undetermined but located in either Rwanda or Burundi.
</item 32>

<item 33>
Little River (Wingecarribee)
The Little River, a watercourse that is part of the Hawkesbury-Nepean catchment, is located in the Southern Highlands region of New South Wales, Australia.
</item 33>

<item 34>
Kakisa Lake
Kakisa Lake is a large lake located in the Northwest Territories, Canada. It is fed by the Kakisa River, and near to the community of Kakisa. An outcropping of
the Kakisa Formation occurs along the side of this lake.
</item 34>

<item 35>
Cabramatta Creek
Cabramatta Creek, an urban watercourse of the Georges River catchment, is located in the south-western region of Sydney, in New South Wales, Australia.
</item 35>

<item 36>
Brodribb River
The Brodribb River is a perennial river of the Snowy River catchment, located in the East Gippsland region of the Australian state of Victoria.
</item 36>

<item 37>
Wallagaraugh River
The Wallagaraugh River is a perennial river of the Genoa River catchment, with its headwaters located in the South Coast region of New South Wales and its lower
reaches located in the East Gippsland region of Victoria, Australia.
</item 37>

<item 38>
Flag Hill (Houtman Abrolhos)
Flag Hill is the highest hill on East Wallabi Island, and the highest point in the Houtman Abrolhos, an archipelago off the coast of Western Australia. It is
located in the north-east of the island; its gazetted location is , but in fact it is located somewhat east of there at about . It is about 15 metres (50 ft)
high.
</item 38>

<item 39>
Tallebudgera Creek Dam
The Tallebudgera Creek Dam, or colloquially Tally Dam, is a decommissioned embankment dam across the upper reaches of the Tallebudgera Creek, located in the
South East region of Queensland, Australia. The initial purpose of the dam from its establishment until its decommissioning during the 1970s was for the supply
of potable water to the Gold Coast region. There is no public access to the dam.
</item 39>

<item 40>
Fuerza Aérea Glacier
Fuerza Aérea Glacier is a glacier on Greenwich Island in the South Shetland Islands, Antarctica, extending in a northeast–southwest direction and in a
southeast–northwest direction and draining the northwest slopes of the Breznik Heights to flow northwestwards into Discovery Bay.
</item 40>

<item 41>
Bardwell Creek
Bardwell Creek, an urban watercourse of the Cooks River catchment, is located in the southern suburbs of Sydney, in New South Wales, Australia.
</item 41>

<item 42>
Chaffey Dam
Chaffey Dam is a minor ungated rock fill with clay core embankment dam with an uncontrolled "morning glory" spillway across the Peel River, located upstream of
the city of Tamworth, in the New England region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply, and water
conservation.
</item 42>

<item 43>
Lake Urana Nature Reserve
The Lake Urana Nature Reserve is a protected nature reserve situated adjacent to Lake Urana, a salt lake, that is located in the Riverina region of New South
Wales in eastern Australia. The reserve is situated near the rural locality of . The lake is shallow and intermittently filled by flooding that forms in a
natural depression. The lake fills every 10 to 20 years and retains water for several years; with no natural outflow, it is drained via evaporation.
</item 43>

<item 44>
Gungarlin River
The Gungarlin River, a perennial river of the Snowy River catchment, is located in the Snowy Mountains region of New South Wales, Australia.
</item 44>

<item 45>
Daggs Falls
The Daggs Falls is a plunge waterfall on Spring Creek that is located in the Darling Downs region of Queensland, Australia.
</item 45>

<item 46>
Naas River
The Naas River, a perennial stream of the Murrumbidgee catchment within the Murray-Darling basin, is located in the Australian Capital Territory, Australia.
</item 46>

<item 47>
Pambula River
Pambula River rises in timbered highlands near the locality of Lochiel and flows generally east, flowing through Pambula Lake, before reaching its mouth into
the Tasman Sea of the South Pacific Ocean near the locality of Pambula Beach. The river descends over its course.
</item 47>

<item 48>
Cold Brook Dam
Cold Brook Dam is a dam in Fall River County, South Dakota in the southwestern part of the state, south of the Black Hills.
</item 48>

<item 49>
Rivers of Fire and Ice
Rivers of Fire and Ice, or African Safari as it was alternately titled, is a Crown International Pictures 1969 motion picture filmed in documentary format.
Directed, written and produced by wildlife photographer Ron Shanin, the film is an account of a safari through "wildest" Africa and explores Africa's diversity
ranging from scorching deserts to the frozen heights of Mt. Kilimanjaro, and the life of the continent's inhabitants. The movie culminates with the eruption of
Mt Kilimanjaro.
</item 49>

<item 50>
Shoalhaven Scheme
The Shoalhaven Scheme is a dual-purpose water supply and hydro-electric power generation scheme located on the South Coast region of New South Wales, Australia.
</item 50>

<item 51>
Xingning Basin
Xingning Basin, located in Xingning, China, is the largest basin in east Guangdong province. It spans 302 km. Ostracode fossils from at least a dozen species in
ten genera have been found there, from both the Early and Late Cretaceous.
</item 51>

<item 52>
ABC Riverina
ABC Riverina is an ABC Local Radio station based in Wagga Wagga and broadcasting to the Riverina and Murrumbidgee Irrigation Area regions in New South Wales.
This includes the towns and cities of Griffith, Goulburn, Leeton and Hay.
</item 52>

<item 53>
Wassaw Sound
Wassaw Sound is a bay of the Atlantic Ocean on the coast of Georgia, United States near Savannah at the mouth of the Wilmington River.
</item 53>

<item 54>
Eswatini
A small, landlocked kingdom, Swaziland is bordered in the North, West and South by the Republic of South Africa and by Mozambique in the East. Swaziland has a
land area of 17,364 km2. Swaziland has four separate geographical regions. These run from North to South and are determined by altitude. Swaziland is located at
approximately 26°30'S, 31°30'E. Swaziland has a wide variety of landscapes, from the mountains along the Mozambican border to savannas in the east and rain
forest in the northwest. Several rivers flow through the country, such as the Great Usutu River.
</item 54>

<item 55>
Wangat River
Wangat River, a perennial river of the Hunter River catchment, is located in the Hunter region of New South Wales, Australia.
</item 55>

<item 56>
Albeni Falls Dam
Albeni Falls Dam is located on the Pend Oreille River between Oldtown, Idaho, and Priest River, Idaho. It is located on the site of a natural waterfall named
Albeni Falls, named after early pioneer Albeni Poirier.
</item 56>

<item 57>
R359 (South Africa)
The R359 is a regional route in the Northern Cape province of South Africa that runs along the south bank of the Orange River from Augrabies Falls through
Augrabies and Kakamas to Upington.
</item 57>

<item 58>
Lostock Dam
Lostock Dam is a minor rockfill and clay core embankment dam with a concrete lined, flip bucket spillway across the Paterson River upstream of the village of
East Gresford in the Hunter region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply and conservation. Mini
hydro-power facilities were retrofitted in 2010. The impounded reservoir is also called Lostock Dam.
</item 58>

<item 59>
Favre Lake (Nevada)
Favre Lake is a glacial tarn in the Ruby Mountains of Elko County, Nevada, United States. It is within the Ruby Mountains Wilderness, which is administered by
the Ruby Mountains Ranger District of the Humboldt-Toiyabe National Forest. The lake is located at the head of Kleckner Canyon, at approximately , and at an
elevation of 9511 feet (2899 m). It has an area of approximately 19 acres (7.7 hectares), and a depth of up to 45 feet (13.7 m). It is one of the sources of
Kleckner Creek, which after exiting the mountains merges with other streams to form the South Fork of the Humboldt River.
</item 59>

<item 60>
Glossopteris Gully
Glossopteris Gully () is a steep-sided, narrow gully on the east side of Bainmedart Cove, Radok Lake, in the Prince Charles Mountains of Antarctica. A three-man
Australian National Antarctic Research Expeditions party camped near the mouth of the gully for a month in January–February, 1969. It was named by the Antarctic
Names Committee of Australia after the "Glossopteris" fossil plant found in the upper part of the gully.
</item 60>

<item 61>
Barcoongere River
Barcoongere River, a watercourse of the Wooli Wooli River catchment, is located in the Northern Rivers region of New South Wales, Australia.
</item 61>

<item 62>
Congo River
The sources of the Congo are in the highlands and mountains of the East African Rift, as well as Lake Tanganyika and Lake Mweru, which feed the Lualaba River,
which then becomes the Congo below Boyoma Falls. The Chambeshi River in Zambia is generally taken as the source of the Congo in line with the accepted practice
worldwide of using the longest tributary, as with the Nile River.
</item 62>

<item 63>
Hargrave River (Nunavut)
The Hargrave River is a river in the Arctic Ocean drainage basin in Kitikmeot Region, Nunavut, Canada. It is on the Kent Peninsula, and has its mouth on Dease
Strait.
</item 63>

<item 64>
Wallingat River
Wallingat River, a watercourse of the Mid-Coast Council system, is located in the Mid North Coast district of New South Wales, Australia.
</item 64>

<item 65>
Wolli Creek
Wolli Creek () is an urban watercourse of the Cooks River catchment located in the southern suburbs of Sydney, in New South Wales, Australia.
</item 65>

<item 66>
Saint-Maurice River
The Saint-Maurice River (Atikamekw: "Tapiskwan sipi") flows North to South in central Quebec from Gouin Reservoir to empty into the Saint Lawrence River at
Trois-Rivières, in the province of Quebec, in Canada. From its source at Gouin Reservoir, located at the same latitude as the Lac Saint-Jean, the river has a
total drop of about 405 meters, to finally reach the St. Lawrence river at Trois-Rivières. The river is 563 km in length and has a drainage basin of 43,300 km²
(16,700 sq.miles). Saint-Maurice river is one of the most important tributaries of the St. Lawrence river.
</item 66>

<item 67>
Kiewa River
The river rises near Clover Power Station, on the slopes of Mount Bogong, the highest mountain in Victoria at . The main river is formed by the confluence of
the Kiewa River East branch and West Kiewa River. The Kiewa River flows generally north northwest, joined by eleven minor tributaries, towards its confluence
with the Murray River, southeast of Albury and east of Wodonga. The main river descends over its course, sedately through cleared farming country downstream of
Mount Beauty; while the West Kiewa River descends over its course, in near-pristine ash and peppermint forest country where the flow is swift, upstream of the
town of Mount Beauty.
</item 67>

<item 68>
Staaten River
The river rises of the western slopes of the Great Dividing Range approximately west of Cairns. The river flows generally northwest to the Staaten River
National Park and then west, joined by eleven minor tributaries before reaching its mouth and emptying into the Gulf of Carpentaria. From source to mouth the
river's waters overflow into intertwining lagoons that create an enormous wetland sanctuary for a vast array of unique wildlife and plants. When the rains of
the wet season cease, the Staaten River retreats from the floodplains and wetlands and becomes little more than a thread trickling down wide sand banks and a
string of important lagoon refuges. The river descends over its course.
</item 68>

<item 69>
Weabonga, New South Wales
Weabonga is a small village on Swamp Oak Creek, about 37 km south west of Walcha, 33 km south-southeast of Limbri, New South Wales, Australia. It is in the
ridges of the Great Dividing Range and is part of the Tamworth Regional Council local government area and Parry County.
</item 69>

<item 70>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 70>

<item 71>
Lake Miers
Lake Miers () is a small lake in Miers Valley, Antarctica, lying east of the snouts of Miers Glacier and Adams Glacier, and filled by meltwater from these
glaciers. A stream from the lake flows down the valley in the warmest weather to reach the coast of Victoria Land. The lake was named after Miers Glacier in
1957 by the New Zealand Blue Glacier Party of the Commonwealth Trans-Antarctic Expedition, 1956–58.
</item 71>

<item 72>
Falling Waters, West Virginia
Falling Waters is a census-designated place (CDP) on the Potomac River in Berkeley County, West Virginia. It is located along Williamsport Pike (US 11) north of
Martinsburg. According to the 2010 census, Falling Waters has a population of 876. An 1887 "Scientific American" article claimed that the first U.S. railroad
was built in Falling Waters in 1814.
</item 72>

<item 73>
Switzerland
Lakes and glaciers cover about 6% of the national territory. The largest lake is Lake Geneva, in western Switzerland shared with France. The Rhône is both the
main source and outflow of Lake Geneva. Lake Constance is the second largest Swiss lake and, like the Lake Geneva, an intermediate step by the Rhine at the
border to Austria and Germany. While the Rhône flows into the Mediterranean Sea at the French Camarque region and the Rhine flows into the North Sea at
Rotterdam in the Netherlands, about 1000 km apart, both springs are only about 22 km apart from each other in the Swiss Alps.
</item 73>

<item 74>
Nile
The Nile (Arabic: النيل ‎) is a major north - flowing river in northeastern Africa, and is commonly regarded as the longest river in the world, though some
sources cite the Amazon River as the longest. The Nile, which is 6,853 km (4,258 miles) long, is an ``international ''river as its drainage basin covers eleven
countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and
Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.
</item 74>

<item 75>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 75>

<item 76>
Toongabbie Creek
Toongabbie Creek, an urban watercourse that is part of the Parramatta River catchment, is located in Greater Western Sydney, New South Wales, Australia.
</item 76>

<item 77>
Namibia
Namibia (i/nəˈmɪbiə/, /næˈ-/), officially the Republic of Namibia (German:  Republik Namibia (help·info); Afrikaans: Republiek van Namibië) is a country in
southern Africa whose western border is the Atlantic Ocean. It shares land borders with Zambia and Angola to the north, Botswana to the east and South Africa to
the south and east. Although it does not border Zimbabwe, a part of less than 200 metres of the Zambezi River (essentially a small bulge in Botswana to achieve
a Botswana/Zambia micro-border) separates it from that country. Namibia gained independence from South Africa on 21 March 1990, following the Namibian War of
Independence. Its capital and largest city is Windhoek, and it is a member state of the United Nations (UN), the Southern African Development Community (SADC),
the African Union (AU), and the Commonwealth of Nations.
</item 77>

<item 78>
Splash Kingdom Waterpark
Splash Kingdom Waterpark (formerly known as Pharaoh's Lost Kingdom) is an Egyptian-beach themed water park, trampoline park, and concert venue located in
Redlands, California, United States. Splash Kingdom is the largest water park in the Inland Empire. The park is known for having the world's tallest enclosed
body-flume waterslide, and the world's tallest free-standing water slide tower. Splash Kingdom also has a Fun Park which includes three race cart tracks, bumper
boats, and mini golf. The park also boasts a concert amphitheater, sports bar, and arcade.
</item 78>

<item 79>
Chott Melrhir
Chott Melrhir () also known as Chott Melghir or Chott Melhir is an endorheic salt lake in northeastern Algeria. It the westernmost part of a series of
depressions, which extend from the Gulf of Gabès into the Sahara. They were created between Miocene and Early Pleistocene as a result of compression
accompanying the formation of the Atlas Mountains. With the maximum area of about , Chott Melrhir is the largest lake in Algeria. It lies almost entirely below
the sea level and contains the lowest point in Algeria, . Its size varies over the year and is usually larger than from east to west. The nearby cities are
Biskra (60 km north-east), El Oued and Touggourt (85 km south).
</item 79>

<item 80>
Mummel River
Mummel River, a watercourse of the Manning River catchment, is located in the Northern Tablelands and Mid North Coast districts of New South Wales, Australia.
</item 80>

<item 81>
Klehini River
The Klehini River is about long from its source in British Columbia to its mouth at the Chilkat River, of which it is the largest tributary. The Klehini River
is renowned for its salmon runs, its biannual congregation of bald eagles—the second largest in the Haines area after the Chilkat River's Council Grounds—and
for the Klehini Falls. The Klehini also delineates the northern boundary of the Chilkat Range.
</item 81>

<item 82>
Lubigi
Lubigi is a swampy wetland on the northern and western outskirts of Kampala, the capital and largest city of Uganda.
</item 82>

<item 83>
Whiteshell River
The Whiteshell River is one of the major rivers in Whiteshell Provincial Park, in southeastern Manitoba, Canada, near the Ontario border. This river is close to
some petroform sites that are about 2000 years old or older. The name "whiteshell" is in reference to the Meegis or cowry shells used by Ojibwa peoples in their
ceremonies and teachings, especially the Midewiwin, and as recorded in their birch bark scrolls.
</item 83>

<item 84>
George W. Childs Recreation Site
The George W. Childs Recreation Site is a former Pennsylvania state park that is the site of a number of cascade waterfalls along Dingmans Creek; it has been
part of the Delaware Water Gap National Recreation Area since 1983. It is located in Dingmans Ferry in Delaware Township, Pike County, Pennsylvania and is named
for the late newspaper publisher George William Childs, whose widow deeded the land to the Commonwealth of Pennsylvania in 1912. The site contains three main
waterfalls: Factory Falls, Fulmer Falls and Deer Leap Falls and is a few miles upstream from Dingmans Falls and Silverthread Falls.
</item 84>

<item 85>
Little Yoho River
The Little Yoho River is a short river in British Columbia that flows east from Kiwetinok Lake, which is the highest named lake in Canada, and into the Yoho
River about upstream from the mouth of the creek that Takakkaw Falls is on. It is probably best known for Laughing Falls, an impressive plunge just above the
river’s mouth that is seen on the way to Twin Falls.
</item 85>

<item 86>
Ngunguru River
The Ngunguru River is a river of the Northland Region of New Zealand's North Island. It initially flows southwest before turning east to flow into a long, wide
estuary which empties into Ngunguru Bay to the northwest of Whangarei. The town of Ngunguru sits on the estuary's north bank at its opening to the bay.
</item 86>

<item 87>
Orange River
Orange Gariep, Oranje, Senqu River Sunset over the Orange River near Upington in the Northern Cape Countries Lesotho, South Africa, Namibia Tributaries - right
Caledon River, Vaal River, Fish River (Namibia) Landmarks Gariep Dam, Augrabies Falls Source Thaba Putsoa - location Maloti Mountains (Drakensberg), Lesotho -
elevation 3,350 m (10,991 ft) Mouth Alexander Bay - location Atlantic Ocean Length 2,200 km (1,367 mi) Basin 973,000 km (375,677 sq mi) Discharge - average 365
m / s (12,890 cu ft / s) The course and watershed of the Orange River, Caledon River and Vaal River. This map shows a conservative border for the watershed.
Specifically, the Kalahari basin is excluded, as some sources say it is endorheic. Some other sources using computational methods show a basin which includes
parts of Botswana (and hence of the Kalahari).
</item 87>

<item 88>
Paterson River
Paterson River, a perennial river that is part of the Hunter River catchment, is located in the Hunter and Mid North Coast regions of New South Wales,
Australia.
</item 88>

<item 89>
Upper Klamath Lake
Upper Klamath Lake (sometimes called Klamath Lake) (Klamath:? ews, ``lake '') is a large, shallow freshwater lake east of the Cascade Range in south - central
Oregon in the United States. The largest body of fresh water by surface area in Oregon, it is approximately 25 miles (40 km) long and 8 miles (13 km) wide and
extends northwest from the city of Klamath Falls. It sits at an average elevation of 4,140 feet (1,260 m).
</item 89>

<item 90>
Mzingwane River
The Mzingwane River, formerly known Umzingwane River as or Umzingwani River is a major left-bank tributary of the Limpopo River in Zimbabwe. It rises near Fort
Usher, Matobo District, south of Bulawayo and flows into the Limpopo River near Beitbridge, downstream of the mouth of the Shashe River and upstream of the
mouth of the Bubye River.
</item 90>

<item 91>
Lake Jabs
Lake Jabs is a small lake next east of Club Lake in the central part of Breidnes Peninsula, Vestfold Hills, Antarctica. The area was photographed by U.S. Navy
Operation Highjump (1946–47), Australian National Antarctic Research Expeditions (1954–58) and the Soviet Antarctic Expedition (1956). The lake was named by the
Antarctic Names Committee of Australia after B.V. Jabs, a weather observer at nearby Davis Station in 1961.
</item 91>

<item 92>
Traub Glacier
Traub Glacier is a glacier on Greenwich Island in the South Shetland Islands, Antarctica extending 2.5 km in northwest-southeast direction and 4 km in
southwest-northeast direction and draining the east slopes of Dryanovo Heights to flow eastwards into Discovery Bay.
</item 92>

<item 93>
Ekulu River
The River Ekulu is a long river and the largest body of water in the city of Enugu in Enugu State, southeastern Nigeria, and it originates in the same city as
well.
</item 93>

<item 94>
Buchan River
The Buchan River ( ) is a perennial river of the Snowy River catchment, located in the Alpine region of the Australian state of Victoria.
</item 94>

<item 95>
Ruaha National Park
Ruaha National Park is the largest national park in Tanzania. The addition of the Usangu Game Reserve and other important wetlands to the park in 2008 increased
its size to about 20,226 square kilometres (7,809 sq mi), making it the largest park in Tanzania and East Africa.
</item 95>

<item 96>
Eritrea
Lions are said to inhabit the mountains of the Gash-Barka Region. There is also a small population of elephants that roam in some parts of the country. Dik-diks
can also be found in many areas. The endangered African wild ass can be seen in Denakalia Region. Other local wildlife include bushbucks, duikers, greater
kudus, klipspringers, African leopards, oryxs and crocodiles., The spotted hyena is widespread and fairly common. Between 1955 and 2001 there were no reported
sightings of elephant herds, and they are thought to have fallen victim to the war of independence. In December 2001 a herd of about 30, including 10 juveniles,
was observed in the vicinity of the Gash River. The elephants seemed to have formed a symbiotic relationship with olive baboons, with the baboons using the
water holes dug by the elephants, while the elephants use the tree-top baboons as an early warning system.
</item 96>

<item 97>
Metsimotlhabe River
The Metsimotlhabe River is the largest river in the Kweneng District of Botswana, draining the area that lies to the south of Molepolole into the Notwane River,
in turn a tributary of the Limpopo River.
</item 97>

<item 98>
Cedar Bayou
Cedar Bayou is a salt water channel on the Texas coast that separates San Jose Island from Matagorda Island. The pass serves as a water exchange between the
Gulf of Mexico and the San Antonio, Matagorda and Aransas Bay systems.
</item 98>

<item 99>
Thoré
The Thoré () is a long river in the Hérault and Tarn "départements", southwestern France. Its source is in the northern part of Rieussec. It flows generally
northwest. It is a left tributary of the Agout into which it flows between Navès and Castres.
</item 99>

<item 100>
Lost Seal Stream
Lost Seal Stream () is a glacial meltwater stream, long, draining from the west margin of Commonwealth Glacier into the northeast end of Lake Fryxell, in Taylor
Valley, Victoria Land, Antarctica. The name was suggested by Diane McKnight, leader of a United States Geological Survey team that studied the hydrology of
streams flowing into Lake Fryxell in several seasons, 1987–94, and commemorates the encounter with a living Weddell seal. The seal wandered into the area north
of Lake Fryxell during November 1990 and was evacuated by helicopter to New Harbour after it entered the camp area. A mummified seal is prominent at the mouth
of the stream.
</item 100>
=== END ITEM id=bf70d1dad8d02ccb ===
