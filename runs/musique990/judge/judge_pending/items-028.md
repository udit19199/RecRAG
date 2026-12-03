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

=== ITEM id=8a51e1641da25072 ===
Gold sentences and facts:
Sentence 0: Major Alfred Charles Leopold (Leo) Bennett, MBE born at West Norwood in London on 31 December 1914, and died at Thames Ditton, Surrey, on 24 September 1971, was a first-class cricketer who played for Northamptonshire for three seasons after the Second World War.
  Fact 0.0: Major Alfred Charles Leopold (Leo) Bennett, MBE, was born at West Norwood in London on 31 December 1914.
  Fact 0.1: Major Alfred Charles Leopold (Leo) Bennett, MBE, died at Thames Ditton, Surrey, on 24 September 1971.
  Fact 0.2: Leo Bennett was a first-class cricketer.
  Fact 0.3: Leo Bennett played for Northamptonshire for three seasons after the Second World War.
Sentence 1: Thames Ditton is a suburban village by and on the River Thames, in the Elmbridge borough of Surrey, England. Apart from a large inhabited island in the river, it lies on the southern bank, centred 12.2 miles (19.6 km) southwest of Charing Cross in central London. Thames Ditton is just outside Greater London but within the Greater London Urban Area as defined by the Office for National Statistics. Its clustered village centre and shopping area on a winding High Street is surrounded by housing, schools and sports areas. Its riverside faces the Thames Path and Hampton Court Palace Gardens and golf course in the London Borough of Richmond upon Thames. Its most commercial area is spread throughout its conservation area and contains restaurants, cafés, shops and businesses.
  Fact 1.0: Thames Ditton is a suburban village by and on the River Thames, in the Elmbridge borough of Surrey, England.
  Fact 1.1: Apart from a large inhabited island in the river, Thames Ditton lies on the southern bank.
  Fact 1.2: Thames Ditton is centred 12.2 miles (19.6 km) southwest of Charing Cross in central London.
  Fact 1.3: Thames Ditton is just outside Greater London but within the Greater London Urban Area as defined by the Office for National Statistics.
  Fact 1.4: Thames Ditton's clustered village centre and shopping area on a winding High Street is surrounded by housing, schools and sports areas.
  Fact 1.5: Thames Ditton's riverside faces the Thames Path and Hampton Court Palace Gardens and golf course in the London Borough of Richmond upon Thames.
  Fact 1.6: Thames Ditton's most commercial area is spread throughout its conservation area and contains restaurants, cafés, shops and businesses.

Retrieved items:
<item 1>
Cape Knowles
Cape Knowles () is a cape rising to , marking the northern side of the entrance to Hilton Inlet, on the east coast of Palmer Land, Antarctica. It was discovered
by members of East Base of the U.S. Antarctic Service in 1940, and named for geologist Paul H. Knowles, leader of the East Base sledging party that surveyed
this coast as far south as Hilton Inlet.
</item 1>

<item 2>
Lake Ainslie
Lake Ainslie on Cape Breton Island is the largest natural freshwater lake in Nova Scotia. The Southwest Margaree River starts at the lake and empties into the
Gulf of Saint Lawrence. The lake is approximately 20 km long and averages 5 km in width.
</item 2>

<item 3>
Minstrel Point
Minstrel Point is a point about midway between Cape Lindsey and Cape Yelcho on the west coast of Elephant Island, in the South Shetland Islands off Antarctica.
It was named by the UK Joint Services Expedition to Elephant Island of 1970–71, after the brig "Minstrel" (Captain MacGregor), a sealer from London, which
anchored north of this feature in February 1821.
</item 3>

<item 4>
Wollaston Peninsula
The Wollaston Peninsula (previously, Wollaston Land) is a west-pointing peninsula located on southwestern Victoria Island, Canada. It is bordered by Prince
Albert Sound to the north, Amundsen Gulf to the west and Dolphin and Union Strait to the south. Most of the peninsula lies in Nunavut's Kitikmeot Region but a
smaller portion lies within the Northwest Territories's Inuvik Region. The peninsula is long, and between wide. Its westernmost point is Cape Baring.
</item 4>

<item 5>
Lake District
The Lake District, also known as the Lakes or Lakeland, is a mountainous region in North West England. A popular holiday destination, it is famous for its
lakes, forests and mountains (or fells) and its associations with the early 19th century writings of William Wordsworth and the other Lake Poets, Beatrix
Potter, and John Ruskin. A National Park was established in 1951 and, following a minor extension in 2016, now covers an area of approximately 2,362 square
kilometres. It was designated as a UNESCO World Heritage Site in 2017.
</item 5>

<item 6>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 6>

<item 7>
Deddick River
The Deddick River is a perennial river of the Snowy River catchment, located in the Alpine region of the Australian state of Victoria.
</item 7>

<item 8>
Ledyard Bridge
The Ledyard Bridge crosses the Connecticut River to connect Hanover, New Hampshire to Norwich, Vermont. It is the third bridge at this crossing to bear the name
of the adventurer John Ledyard.
</item 8>

<item 9>
Lake District
The Lake District is located entirely within the county of Cumbria. All the land in England higher than 3,000 feet (914 m) above sea level lies within the
National Park, including Scafell Pike, the highest mountain in England. It also contains the deepest and longest bodies of water in England, Wast Water and
Windermere.
</item 9>

<item 10>
Paul-Louis Halley
The inquest into the death of Paul-Louis Halley took place in Oxford, England, in late October 2005. A jury returned a verdict of accidental death.
</item 10>

<item 11>
Alfred, Lord Tennyson
The Right Honourable The Lord Tennyson FRS Alfred Tennyson, 1st Baron Tennyson, by George Frederic Watts (1817 - 1904) 6 August 1809 Somersby, Lincolnshire,
England 6 October 1892 (1892 - 10 - 06) (aged 83) Lurgashall, Sussex, England Resting place Westminster Abbey Occupation Poet Laureate (1850 - 1892) Alma mater
Trinity College, Cambridge (no degree) Literary movement Victorian Spouse Emily Sellwood (m. 1850) Children Hallam Tennyson, 2nd Baron Tennyson Hon. Lionel
Tennyson
</item 11>

<item 12>
Shark River Inlet
The Shark River Inlet is an inlet that connects the Atlantic Ocean with the Shark River, located entirely in Monmouth County, New Jersey, United States. The
Shark River Inlet acts as a border between the towns of Belmar and Avon-by-the-Sea at the Atlantic Ocean. The Shark River Inlet is the only river inlet
exclusively in Monmouth County that drains directly into the Atlantic Ocean; the Shrewsbury and Navesink rivers drain into Sandy Hook Bay (part of the much
larger Lower New York Bay), and the Manasquan River is shared with Ocean County.
</item 12>

<item 13>
Storavatnet
Storavatnet is a lake just southwest of the village of Loddefjord in Bergen, Hordaland county, Norway. The long lake is located in the borough of Laksevåg, west
of the city center of Bergen.
</item 13>

<item 14>
Territorial waters
Territorial waters or a territorial sea, as defined by the 1982 United Nations Convention on the Law of the Sea, is a belt of coastal waters extending at most
12 nautical miles (22.2 km; 13.8 mi) from the baseline (usually the mean low - water mark) of a coastal state. The territorial sea is regarded as the sovereign
territory of the state, although foreign ships (civilian) are allowed innocent passage through it, or transit passage for straits; this sovereignty also extends
to the airspace over and seabed below. Adjustment of these boundaries is called, in international law, maritime delimitation.
</item 14>

<item 15>
Panega Glacier
Panega Glacier (Lednik Panega \'led-nik 'pa-ne-ga\) on Varna Peninsula, Livingston Island in the South Shetland Islands, Antarctica is situated southeast of the
northeastern portion of Saedinenie Snowfield, south of Rose Valley Glacier, southwest of Debelt Glacier and north of lower Kaliakra Glacier. It drains the
southeast slopes of Vidin Heights and flows into Moon Bay between Helis Nunatak and Perperek Knoll. The glacier extends in the southeast-northwest direction,
and in the southwest-northeast direction. It is named after Zlatna Panega River in northern Bulgaria.
</item 15>

<item 16>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 16>

<item 17>
Glossopteris Gully
Glossopteris Gully () is a steep-sided, narrow gully on the east side of Bainmedart Cove, Radok Lake, in the Prince Charles Mountains of Antarctica. A three-man
Australian National Antarctic Research Expeditions party camped near the mouth of the gully for a month in January–February, 1969. It was named by the Antarctic
Names Committee of Australia after the "Glossopteris" fossil plant found in the upper part of the gully.
</item 17>

<item 18>
Lansdowne River
Lansdowne River, a watercourse of the Manning River catchment, is located in the Mid North Coast district of New South Wales, Australia.
</item 18>

<item 19>
Lambly Creek
Lambly Creek is located in the Okanagan region of British Columbia. The creek flows into Okanagan Lake from the west across from Kelowna. Lambly Creek is also
known as Bear Creek. In 1876, gold was discovered in the Creek. The creek was mined for gold. Gold Nuggets with a $5 value have been recovered from the creek.
</item 19>

<item 20>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 20>

<item 21>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 21>

<item 22>
Dead Horse Bay
Dead Horse Bay is a small water body off Barren Island, between the Gerritsen Inlet and Rockaway Inlet in the New York City borough of Brooklyn.
</item 22>

<item 23>
Debussy Heights
Debussy Heights is a minor mountain range rising to (at Ravel Peak) east of Mozart Ice Piedmont in the north part of Alexander Island, Antarctica. The feature
was first spotted and mapped, from air photos taken by the Ronne Antarctic Research Expedition, 1947–48, by D. Searle of the Falkland Islands Dependencies
Survey in 1960, and was named by the UK Antarctic Place-Names Committee after Claude Debussy, the French composer (1862-1918).
</item 23>

<item 24>
Silver Lake (Harrisville, New Hampshire)
Silver Lake is a water body located in Cheshire County in southwestern New Hampshire, United States, in the towns of Harrisville and Nelson. Water from Silver
Lake flows via Minnewawa Brook and The Branch to the Ashuelot River, a tributary of the Connecticut River.
</item 24>

<item 25>
Bethania, Queensland
Bethania is a suburb of Logan City, Queensland, Australia. It is situated on the main Beenleigh railway line and lies south of the Logan River. The lower lying
areas near the river occasionally suffer floods.
</item 25>

<item 26>
Hampton Bluffs
The Hampton Bluffs () are a group of three rock bluffs on the east side of Larsen Inlet, Graham Land, Antarctica. They were mapped from surveys by the Falkland
Islands Dependencies Survey (FIDS) (1960–61), and were named by the UK Antarctic Place-Names Committee for Ian F.G. Hampton, an FIDS physiologist at Hope Bay in
1959 and 1960.
</item 26>

<item 27>
Bouvier Beale
Beale was born on February 13, 1922, in New York City, New York. He was the youngest son of Phelan Beale Sr. and his wife Edith Ewing Bouvier Beale (known as
"Big Edie"), daughter of his father's law partner, John Vernou Bouvier Jr. Beale grew up at Grey Gardens at 3 West End Road in the wealthy Georgica Pond
neighborhood in East Hampton on Long Island. Beale was known as "Buddy" to his friends and family. He attended Westminster School in Simsbury, Connecticut.
</item 27>

<item 28>
Mono Lake Committee
The Mono Lake Committee (MLC) is an environmental organization based in Lee Vining, California in the United States. Its mission is to preserve Mono Lake, by
reducing diversions of water from the Eastern Sierra watersheds by the Los Angeles Department of Water and Power (LADWP).
</item 28>

<item 29>
Georgian Bay
Georgian Bay (French: Baie Georgienne) is a large bay of Lake Huron, located entirely within Ontario, Canada. The main body of the bay lies east of the Bruce
Peninsula and Manitoulin Island. To its northwest is the North Channel.
</item 29>

<item 30>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 30>

<item 31>
Lonnie Dennis
Lonnie Dennis (born December 10, 1937) is a former professional Canadian football player with the Canadian Football League's the British Columbia Lions. After
playing college football at Brigham Young University, Dennis spent his entire 9-year CFL career as an offensive lineman for the Lions. He was named CFL All-Star
in 1963 and 1964, and was a part of the Lions Grey Cup victory in 1964.
</item 31>

<item 32>
Valdes Peninsula
The coastline is inhabited by marine mammals, like sea lions, elephant seals and fur seals. Southern right whales can be found in Golfo Nuevo and Golfo San
José, protected bodies of water located between the peninsula and the Patagonian mainland. These baleen whales come here between May and December, for mating
and giving birth, because the water in the gulf is quieter and warmer than in the open sea. Orcas can be found off the coast, in the open sea off the peninsula.
In this area, they are known to beach themselves on shore to capture sea lions and elephant seals.
</item 32>

<item 33>
Taggerty River
The Taggerty River, a minor inland perennial river of the Goulburn Broken catchment, part of the Murray-Darling basin, is located in the lower South Eastern
Highlands bioregion and Northern Country/North Central regions of the Australian state of Victoria. The headwaters of the Taggerty River rise on the
northwestern slopes of the Yarra Ranges, below Lake Mountain and descend to flow into the Steavenson River near .
</item 33>

<item 34>
Lake Urana Nature Reserve
The Lake Urana Nature Reserve is a protected nature reserve situated adjacent to Lake Urana, a salt lake, that is located in the Riverina region of New South
Wales in eastern Australia. The reserve is situated near the rural locality of . The lake is shallow and intermittently filled by flooding that forms in a
natural depression. The lake fills every 10 to 20 years and retains water for several years; with no natural outflow, it is drained via evaporation.
</item 34>

<item 35>
South Channel
South Channel is a small channel in the United States located in Massachusetts Bay near Boston, Massachusetts. It runs alongside Devils Back and Aldridge Ledge
from northeast of Ram Head to the western coast of Commissioners Ledge.
</item 35>

<item 36>
Mount Wilbye
Mount Wilbye () is the highest peak (about ) of the Lassus Mountains in the north part of Alexander Island, Antarctica. It is situated 10.24 km north by west of
Mount Devol. The mountain was first mapped from air photos taken by the Ronne Antarctic Research Expedition in 1947–48, by Searle of the Falkland Islands
Dependencies Survey in 1960. Named by United Kingdom Antarctic Place-Names Committee after John Wilbye (1574–1638), English madrigal composer.
</item 36>

<item 37>
Lake of Bays
Lake of Bays is a township within the District Municipality of Muskoka, Ontario, Canada. The township, situated north of Toronto, is named after the Lake of
Bays. During the 2016 census, the township had a population of 3,167 and encompassed of land.
</item 37>

<item 38>
New Haven, Connecticut
Lighthouse Point Park, a public beach run by the city, was a popular tourist destination during the Roaring Twenties, attracting luminaries of the period such
as Babe Ruth and Ty Cobb. The park remains popular among New Haveners, and is home to the Five Mile Point Lighthouse, constructed in 1847, and the Lighthouse
Point Carousel, constructed in 1916. Five Mile Point Light was decommissioned in 1877 following the construction of Southwest Ledge Light at the entrance of the
harbor, which remains in service to this day. Both of the lighthouses and the carousel are listed on the National Register of Historic Places.
</item 38>

<item 39>
Leo Bennett
Major Alfred Charles Leopold (Leo) Bennett, MBE born at West Norwood in London on 31 December 1914, and died at Thames Ditton, Surrey, on 24 September 1971, was
a first-class cricketer who played for Northamptonshire for three seasons after the Second World War.
</item 39>

<item 40>
Swift River (Teslin Lake)
The Swift River is a river that begins in Yukon Territory and flows southwest into British Columbia to its mouth at the east side of Teslin Lake on the Teslin
River system. The river drains the uppermost portion of the Cassiar Mountains and in its lower reaches traverses the Nisutlin Plateau, which lies along the east
side of Teslin Lake north of the mouth of the Jennings River, which is to the south of the Swift.
</item 40>

<item 41>
Vatsvatnet
Vatsvatnet is a lake in the municipality of Vindafjord in Rogaland county, Norway. The lake lies south of the European route E134 highway and north of the
village of Vats. The long, narrow lake is long, and has a maximum width of . The primary outflow of the lake is the river Åmselva which flows south into the
Vatsfjorden.
</item 41>

<item 42>
Thames Ditton
Thames Ditton is a suburban village by and on the River Thames, in the Elmbridge borough of Surrey, England. Apart from a large inhabited island in the river,
it lies on the southern bank, centred 12.2 miles (19.6 km) southwest of Charing Cross in central London. Thames Ditton is just outside Greater London but within
the Greater London Urban Area as defined by the Office for National Statistics. Its clustered village centre and shopping area on a winding High Street is
surrounded by housing, schools and sports areas. Its riverside faces the Thames Path and Hampton Court Palace Gardens and golf course in the London Borough of
Richmond upon Thames. Its most commercial area is spread throughout its conservation area and contains restaurants, cafés, shops and businesses.
</item 42>

<item 43>
Metsimotlhabe River
The Metsimotlhabe River is the largest river in the Kweneng District of Botswana, draining the area that lies to the south of Molepolole into the Notwane River,
in turn a tributary of the Limpopo River.
</item 43>

<item 44>
Lake Miers
Lake Miers () is a small lake in Miers Valley, Antarctica, lying east of the snouts of Miers Glacier and Adams Glacier, and filled by meltwater from these
glaciers. A stream from the lake flows down the valley in the warmest weather to reach the coast of Victoria Land. The lake was named after Miers Glacier in
1957 by the New Zealand Blue Glacier Party of the Commonwealth Trans-Antarctic Expedition, 1956–58.
</item 44>

<item 45>
Lake Jabs
Lake Jabs is a small lake next east of Club Lake in the central part of Breidnes Peninsula, Vestfold Hills, Antarctica. The area was photographed by U.S. Navy
Operation Highjump (1946–47), Australian National Antarctic Research Expeditions (1954–58) and the Soviet Antarctic Expedition (1956). The lake was named by the
Antarctic Names Committee of Australia after B.V. Jabs, a weather observer at nearby Davis Station in 1961.
</item 45>

<item 46>
Beaconsfield, Queensland
Beaconsfield is a suburb of Mackay Region, Queensland, Australia. It is located north of Mackay. At the 2011 census, it had a population of 4,934.
</item 46>

<item 47>
Swimming Home
Swimming Home is a novel by British writer Deborah Levy, published on 10 September 2012. The short novel deals with the experiences of poet Joe Jacobs, when his
family vacation is interrupted by a fanatical reader.
</item 47>

<item 48>
Kilaben Bay, New South Wales
Kilaben Bay is a suburb of the city of Lake Macquarie in the Hunter Region of New South Wales, Australia. It is named for the bay of the same name that lies to
the south of the suburb. The suburb's western boundary is heavily forested. Kilaben Bay is one of many suburbs that ring Lake Macquarie, Lake Munmorah, and
Tuggerah Lake. Kilaben Bay is part of the West Ward of the City of Lake Macquarie local government area. For telephone call charges, Kilaben Bay is within the
local call zone of the City of Newcastle.
</item 48>

<item 49>
Partridge Lake (BC-Yukon)
Partridge Lake is a lake in the Yukon and British Columbia, Canada that is part of the Bering Sea drainage basin. The primary inflow, at the south, and outflow,
at the north, is the Partridge River, which flows via Bennett Lake, the Nares River, Tagish Lake, the Tagish River and the Yukon River to the Bering Sea. A
secondary inflow, at the southwest, is Jones Creek.
</item 49>

<item 50>
Black Lake (Michigan)
Black Lake is located in Cheboygan and Presque Isle counties in northern Michigan, United States. With a surface area of , it is the seventh largest inland lake
in Michigan. The largest body of water in the Black River watershed, it drains through the Lower Black and Cheboygan rivers into Lake Huron. Black Lake is a
summer destination for many families from the suburban Detroit area and from other nearby states as well as residents of the neighboring town of Onaway.
</item 50>

<item 51>
The Beach (film)
The Beach is a 2000 English - language drama film directed by Danny Boyle and based on the 1996 novel of the same name by Alex Garland, which was adapted for
the film by John Hodge. The film stars Leonardo DiCaprio, Tilda Swinton, Virginie Ledoyen, Guillaume Canet, and Robert Carlyle. It was filmed on the Thai island
Koh Phi Phi.
</item 51>

<item 52>
Fatal Bond
Fatal Bond is a 1991 Australian erotic thriller film, directed by Vince Monton, starring Linda Blair and Jerome Ehlers. It was filmed in the Northern Beaches
area of Sydney, Australia, including Narrabeen Caravan Park.
</item 52>

<item 53>
Gibbs Point
Gibbs Point, a rock point on the Antarctic Peninsula, the most northern area of the continent of Antarctica, was named for African American Antarctic explorer,
George W. Gibbs, Jr. on September 2, 2009. On that date, the Advisory Committee on Antarctic Names (U.S. Board on Geographic Names) confirmed the place name in
Antarctica for Gibbs as the first black explorer to set foot on the continent. Gibbs Point is a rock point forming the northwest entrance to Gaul Cove, on the
northeast of Horseshoe Island, Marguerite Bay, Antarctic Peninsula.
</item 53>

<item 54>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 54>

<item 55>
Lime Kiln Valley AVA
The Lime Kiln Valley AVA is an American Viticultural Area located in the larger Cienega Valley AVA in San Benito County, California. This appellation spans and
was granted AVA status in 1982. The soil in the region is composed of foundations of limestone and dolomite with sandy, gravelly loam above. The area has a wide
diurnal temperature variation of up to , with daytime temperatures in to range during the summer growing seasons. The AVA is home to old vine Mourvedre
plantings.
</item 55>

<item 56>
Lake District
It is located entirely within the county of Cumbria, and all the land in England higher than 3,000 feet (910 m) above sea level lies within the National Park,
including Scafell Pike, the highest mountain in England. It also contains the deepest and longest bodies of water in England, respectively Wast Water and
Windermere.
</item 56>

<item 57>
Striation Valley
Striation Valley is a valley trending south-east towards George VI Sound, lying immediately north of Jupiter Glacier, near the east coast of Alexander Island,
Antarctica. The valley was first surveyed by a field party from the Department of Geography at the University of Aberdeen, with British Antarctic Survey
support, in 1978-79. The name derives from glacial striations found on rocks in the valley. The site lies within Antarctic Specially Protected Area (ASPA)
No.147.
</item 57>

<item 58>
Lake Manzala
Lake Manzala ( "baḥīrat manzala"), also Manzaleh, is a brackish lake, sometimes called a lagoon, in northeastern Egypt on the Nile Delta near Port Said and a
few miles from the ancient ruins at Tanis. It is the largest of the northern deltaic lakes of Egypt. As of 2008 it is 47 km long and 30 km wide.
</item 58>

<item 59>
Hod Lisenbee
Lisenbee was born on September 23, 1898, in Clarksville, Tennessee, to John M. Lisenbee and Sarah Adiline Lisenbee, both of Clarksville, the second of six
children. He attended Southwestern Presbyterian University, now Austin Peay State University in Clarksville, Tennessee, and he was married to Ms. Carrie West, a
nurse graduate student. Together they had two daughters.
</item 59>

<item 60>
Tathlina Lake
Tathlina Lake is a large, shallow lake, located in the Northwest Territories, Canada. An outcropping of the Kakisa Formation occurs along the side of this lake.
</item 60>

<item 61>
Leo Harris
Leo A. Harris (August 6, 1904 – April 22, 1990) was an American athlete, coach, and athletic director. He played college football at Stanford University,
coached football and basketball at Fresno State College, and was the first athletic director for the University of Oregon, bringing success to a financially
troubled system. He was also known for his handshake deal with Walt Disney that permitted the University of Oregon to use the likeness of Donald Duck as the
basis for its mascot, the Oregon Duck.
</item 61>

<item 62>
East Lake (Oregon)
East Lake is one of the twin lakes that occupy part of the Newberry Crater or caldera in Central Oregon, United States. It is located in the Deschutes National
Forest near the city of La Pine. The caldera was formed over 500,000 years ago from volcanic eruptions. East Lake's water comes from snow melt, rain fall, and
hot springs only. The average depth is , at the deepest point, and covers . East Lake is about higher in elevation and is to the east of its twin, Paulina Lake.
</item 62>

<item 63>
Inverleith Harbour
Inverleith Harbour is a small bay between Andrews Point and Briggs Peninsula along the northeast coast of Anvers Island, in the Palmer Archipelago, Antarctica.
It was presumably discovered by whalers working in this area who gave the name "Inverleith" or "Leith Harbour". "Inverleith Harbour" ("inver" meaning the place
of meeting of rivers or where a river falls into the sea or lake) is recommended because the name "Leith Harbour" is used elsewhere in the Antarctic. Leith,
Scotland, is the home of Salvesen and Company, a whaling firm which has operated extensively in Antarctic waters.
</item 63>

<item 64>
Lee Glacier
Lee Glacier () is a glacier flowing southeast into Jorda Glacier, in the Churchill Mountains, Antarctica. Mount Frost and Mount Coley are located at its head.
The glacier was named in honor of Sandra Lee, a former New Zealand Minister of Conservation, for her contribution to environmental protection in Antarctica and
its surrounding waters.
</item 64>

<item 65>
Lemmon Valley, Nevada
Lemmon Valley is a census-designated place (CDP) in Washoe County, Nevada, United States. The population was 5,040 at the 2010 census. It is a northern suburb
of the city of Reno and is part of the Reno–Sparks Metropolitan Statistical Area. Prior to 2010 it was listed by the U.S. Census Bureau as part of the Lemmon
Valley–Golden Valley CDP.
</item 65>

<item 66>
Lion (automobile)
The Lion was an automobile built in Adrian, Michigan, United States, by the Lion Motor Car Company from 1909-12. The Lion had a four-cylinder 40 hp engine, and
was available in at least three body types. The 1912 model cost $1,600 and came equipped with internal expanding brakes with drums of diameter. A fire in 1912
destroyed 150 cars in the factory, and the company never recovered and closed. Only two examples remain; one in a museum in Adrian, Michigan and another in
Australia.
</item 66>

<item 67>
A River Runs Through It (film)
Soon after the fishing excursion, Norman is again contacted by the police. They tell him that Paul has been found beaten to death in an alley, and that all the
bones in his right hand have also been broken. Norman goes home and tells his parents the sad news. The story then jumps ahead a few years to a sermon being
given by John with Mrs. Maclean, Norman, Jessie and their two children in attendance. The narrator mentions that John dies soon after this sermon. The last
scene is of Norman as an old man, back in the Montana river where he used to fish with his family many years before. He mentions that nearly everyone from his
youth is dead, including Jessie, and that he is haunted by waters.
</item 67>

<item 68>
Devil Hole Run
Devil Hole Run (also known as Devil's Hole Run) is a tributary of Little Fishing Creek in Columbia County, Pennsylvania, in the United States. It is
approximately long and flows through Pine Township. The stream is mostly surrounded by forested land and it is part of a Locally Significant Area listed on the
Columbia County Natural Areas Inventory. It has a single named tributary. Plantlife common in the vicinity of the stream include hemlock trees. Trout inhabit
the stream itself.
</item 68>

<item 69>
Whihala Beach County Park
Whihala Beach County Park is a park in Whiting, Indiana, United States, located at 1561 Park Rd. It is a public beach with available life guards. The beach was
previously named Whiting Beach.
</item 69>

<item 70>
Hoek Glacier
Hoek Glacier () is a glacier flowing into Dimitrov Cove northeast of Veshka Point on the northwest coast of Velingrad Peninsula on Graham Coast in Graham Land,
Antarctica, southward of the Llanquihue Islands. It was charted by the British Graham Land Expedition under John Rymill, 1934–37, and was named by the UK
Antarctic Place-Names Committee in 1959 for Henry W. Hoek (1878–1951), a pioneer Swiss (formerly German) ski-mountaineer and author of one of the earliest
skiing manuals.
</item 70>

<item 71>
Beaverdell
Beaverdell is an unincorporated settlement in the Monashee Country of the Southern Interior of British Columbia, Canada, which lies to the east of the Okanagan
Valley and north of the Boundary Country region. It is located midway along the West Kettle River between Kelowna and Rock Creek along British Columbia Highway
33.
</item 71>

<item 72>
Tatla Lake
Tatla Lake is a freshwater lake in the West Chilcotin area of British Columbia, Canada, situated just east of the community of Tatla Lake, British Columbia.
This long, narrow lake, known for good kokanee fishing, is part of the Fraser River drainage basin.
</item 72>

<item 73>
Wilkes Land
Wilkes Land is a large district of land in eastern Antarctica, formally claimed by Australia as part of the Australian Antarctic Territory, though the validity
of this claim has been placed for the period of the operation of the Antarctic Treaty, to which Australia is a signatory. It fronts on the southern Indian Ocean
between Queen Mary Coast and Adelie Land, extending from Cape Hordern in 100°31' E to Pourquoi Pas Point, in 136°11' E. The region extends as a sector about
2600 km towards the South Pole, with an estimated land area of 2,600,000 km², mostly glaciated. It is further subdivided in the following coastal areas which
can also be thought of as sectors extending to the South Pole:
</item 73>

<item 74>
Lee Vining, California
Lee Vining (formerly, Leevining, Poverty Flat, and Lakeview) is a census-designated place in Mono County, California, United States. It is located
south-southeast of Bridgeport, at an elevation of 6781 feet (2067 m). Lee Vining is located on the southwest shore of Mono Lake. The population was 222 as of
the 2010 census, down from 250 reported as of 2000 by Mono County. At the previous census (1990) the town population was 398, and at the census before that
(1980) it was 315.
</item 74>

<item 75>
Death of a Composer
The Death of a Composer is a series of ten opera libretti by Peter Greenaway dealing with the deaths of ten 20th-century composers from Anton Webern to John
Lennon. All ten composers left behind ten common clues related to their deaths. Greenaway was interested in this commonality and explored this in the operas,
each written or to be written by a different composer. Louis Andriessen finished "Rosa - A Horse Drama" in 1995. Geoffrey Fallthius is a fictional character
from Greenaway's "The Falls", a pupil of Tulse Luper. Indeed, aside from Webern and Lennon, all of the composers are fictitious.
</item 75>

<item 76>
Klehini River
The Klehini River is about long from its source in British Columbia to its mouth at the Chilkat River, of which it is the largest tributary. The Klehini River
is renowned for its salmon runs, its biannual congregation of bald eagles—the second largest in the Haines area after the Chilkat River's Council Grounds—and
for the Klehini Falls. The Klehini also delineates the northern boundary of the Chilkat Range.
</item 76>

<item 77>
Tebesa Nemine
Tebesa Nemine (born 8 February 1986 in Delta State, Nigeria) is a competitive swimmer from Nigeria and an aspiring Olympian. He is best known for winning 12
gold medals and one silver medal at the KADA 2009 Nigerian National Sports Festival in Kaduna.
</item 77>

<item 78>
Silver Lake (Madison, New Hampshire)
Silver Lake is a water body located in Carroll County in eastern New Hampshire, United States, in the town of Madison. The village of Silver Lake within Madison
lies at the north end of the lake. Water from Silver Lake flows via the West Branch, through the Ossipee Pine Barrens to Ossipee Lake and ultimately to the Saco
River in Maine.
</item 78>

<item 79>
Death Unexplained
Death Unexplained is a British documentary series about the investigation of deaths in West London. It was shown on BBC One in February 2012 and follows coroner
Alison Thompson, pathologists and other staff who deal with over 4,000 cases per year. The team works in co-operation with her to determine the cause of
initially unexplained deaths which occur in her jurisdiction. Each episode is 40 minutes long.
</item 79>

<item 80>
James Hemming
James Hemming died in Kingston Hospital, Kingston upon Thames, leaving an estate worth £1,615,879 net. Beneficiaries from his will included Oxfam, National
Children's Bureau, Amnesty International UK, Friends of the Earth, World Wide Fund for Nature, Greenpeace, Cancer Research Campaign, British Humanist
Association, Arthritis and Rheumatism Council, Unicef, and the Adlerian Society for Individual Psychology.
</item 80>

<item 81>
Favre Lake (Nevada)
Favre Lake is a glacial tarn in the Ruby Mountains of Elko County, Nevada, United States. It is within the Ruby Mountains Wilderness, which is administered by
the Ruby Mountains Ranger District of the Humboldt-Toiyabe National Forest. The lake is located at the head of Kleckner Canyon, at approximately , and at an
elevation of 9511 feet (2899 m). It has an area of approximately 19 acres (7.7 hectares), and a depth of up to 45 feet (13.7 m). It is one of the sources of
Kleckner Creek, which after exiting the mountains merges with other streams to form the South Fork of the Humboldt River.
</item 81>

<item 82>
McLean Glacier
McLean Glacier () is a tributary glacier located north of Mount Hemphill in the southwest part of the Anare Mountains, Antarctica, draining west and entering
the lower part of Ebbe Glacier just south of Beaman Glacier. It was named by the Advisory Committee on Antarctic Names for Kenneth S. McLean, a topographic
engineer with the United States Geological Survey Topo East–West party that surveyed this area in the 1962–63 season.
</item 82>

<item 83>
Imperial Palace (novel)
Published in 1930, the year before Bennett's death, the novel follows the daily workings of a hotel modelled on the Savoy Hotel in London. The central
character, Evelyn Orcham, is the director of the hotel.
</item 83>

<item 84>
Point Addis Marine National Park
The Point Addis Marine National Park is a protected marine national park located near Anglesea on the Surf Coast region of Victoria, Australia. The marine park
extends along of coastline east of Anglesea, around Point Addis to the eastern end of Bells Beach and offshore to the limit of Victorian waters.
</item 84>

<item 85>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 85>

<item 86>
Lloyd Andrews Hamilton
First Lieutenant Lloyd Andrews Hamilton (13 June 1894 – 24 August 1918) was a World War I flying ace credited with ten aerial victories. During five months of
1918 he became an ace with the Royal Air Force (RAF) and then again with the United States Air Service (USAS). Hamilton Air Force Base is named after him.
</item 86>

<item 87>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 87>

<item 88>
Leo Wright
Leo Wright (December 14, 1933 in Wichita Falls, Texas – January 4, 1991 in Vienna) was an American jazz musician who played alto saxophone, flute and clarinet.
He played with Charles Mingus, Kenny Burrell, Johnny Coles, Blue Mitchell and Dizzy Gillespie in the late 1950s, early 1960s and in the late 1970s.
</item 88>

<item 89>
Teufelsbäder
The Teufelsbäder ("Devil's Baths") is the name of a moor landscape near Osterode am Harz in the Harz Mountains of central Germany. It lies within the nature
reserve of the same name southeast of Augustental on the B 243 federal road.
</item 89>

<item 90>
Bravo Glacier
Bravo Glacier is a glacier on Greenwich Island in the South Shetland Islands, Antarctica extending 2.1 km in northwest-southeast direction and 2.3 km in
southwest-northeast direction and draining the south slopes of Dryanovo Heights to flow southeastwards into Shopski Cove.
</item 90>

<item 91>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 91>

<item 92>
Vestal Goodman
Vestal Goodman died at the age 74 of complications from influenza while on Christmas vacation in Florida with her family. She died in the ambulance on the way
to the hospital in Celebration, Florida. Her son Rick said it was very appropriate for her death that it would happen in a place called Celebration.
</item 92>

<item 93>
Pambula River
Pambula River rises in timbered highlands near the locality of Lochiel and flows generally east, flowing through Pambula Lake, before reaching its mouth into
the Tasman Sea of the South Pacific Ocean near the locality of Pambula Beach. The river descends over its course.
</item 93>

<item 94>
Lake Helena
Lake Helena is a body of water along Prickly Pear Creek in the Helena Valley of Lewis and Clark County in southwestern Montana. It is in size and is above sea
level.
</item 94>

<item 95>
Harmony Point
Harmony Point is a point which lies close west of Harmony Cove and forms the western extremity of Nelson Island, in the South Shetland Islands of Antarctica. It
was charted in 1935 by Discovery Investigations personnel on the "Discovery II", and named from association with Harmony Cove.
</item 95>

<item 96>
Lost Seal Stream
Lost Seal Stream () is a glacial meltwater stream, long, draining from the west margin of Commonwealth Glacier into the northeast end of Lake Fryxell, in Taylor
Valley, Victoria Land, Antarctica. The name was suggested by Diane McKnight, leader of a United States Geological Survey team that studied the hydrology of
streams flowing into Lake Fryxell in several seasons, 1987–94, and commemorates the encounter with a living Weddell seal. The seal wandered into the area north
of Lake Fryxell during November 1990 and was evacuated by helicopter to New Harbour after it entered the camp area. A mummified seal is prominent at the mouth
of the stream.
</item 96>

<item 97>
Found Drowned
Found Drowned is an oil painting by George Frederic Watts, c. 1850, inspired by Thomas Hood's 1844 poem "The Bridge of Sighs".
</item 97>

<item 98>
Jesse Bennett
Dr. Jesse Bennett (July 10, 1769 -- July 13, 1842) was the first American physician to perform a successful Caesarean section, which he performed on his own
wife at the birth of their only child on January 14, 1794.
</item 98>

<item 99>
Store Lungegårdsvannet
Store Lungegårdsvannet is a bay located in the city and municipality of Bergen in Hordaland county, Norway. The bay separates the city centre, located in the
borough of Bergenhus, from the southern boroughs of the city, Årstad, Fana, and Ytrebygda. The bay is situated at the end of the Puddefjorden.
</item 99>

<item 100>
Paul Leo
Paul Leo was the youngest son of the Classical Philologist Friedrich Leo (1851-1914) and Cécile Leo née Hensel (1858-1928). Both parents came from families who
were assimilated German Jews, having converted to Lutheranism in the early 19th century. After the death of their father, the family lived in reduced
circumstances that were made worse by the Depression of the 1920s.
</item 100>
=== END ITEM id=8a51e1641da25072 ===

=== ITEM id=e7ebaac9f63bb93f ===
Gold sentences and facts:
Sentence 0: Wilson Phillips is an American vocal group consisting of Carnie Wilson, Wendy Wilson, and Chynna Phillips, the daughters, respectively, of Brian Wilson of The Beach Boys and of John and Michelle Phillips of The Mamas & the Papas.
  Fact 0.0: Wilson Phillips is an American vocal group.
  Fact 0.1: Wilson Phillips consists of Carnie Wilson, Wendy Wilson, and Chynna Phillips.
  Fact 0.2: Carnie Wilson and Wendy Wilson are daughters of Brian Wilson of The Beach Boys.
  Fact 0.3: Chynna Phillips is a daughter of John and Michelle Phillips of The Mamas & the Papas.
Sentence 1: Victim of Romance is singer and songwriter Michelle Phillips' first and only solo album, and was released in February 1977 (see 1977 in music). The record was unsuccessful and Phillips (previously with The Mamas & the Papas) then favored her acting career. The front cover photography was by Terry O'Neill.
  Fact 1.0: Victim of Romance is the first and only solo album of singer and songwriter Michelle Phillips.
  Fact 1.1: Victim of Romance was released in February 1977.
  Fact 1.2: Victim of Romance was unsuccessful.
  Fact 1.3: Michelle Phillips favored her acting career after Victim of Romance.
  Fact 1.4: Michelle Phillips was previously with The Mamas & the Papas.
  Fact 1.5: The front cover photography of Victim of Romance was by Terry O'Neill.

Retrieved items:
<item 1>
Victim of Romance
Victim of Romance is singer and songwriter Michelle Phillips' first and only solo album, and was released in February 1977 (see 1977 in music). The record was
unsuccessful and Phillips (previously with The Mamas & the Papas) then favored her acting career. The front cover photography was by Terry O'Neill.
</item 1>

<item 2>
Audrey Rose (novel)
Audrey Rose is a novel written by Frank De Felitta, published in 1975. about a couple confronted with the idea that their young daughter might be the
reincarnation of another man's child. The book was inspired by an incident in which De Felitta's young son began displaying unusual talents and interests,
leading an occultist to suggest to De Felitta that the child might be remembering a previous life. The book was followed by a 1982 sequel, "For Love of Audrey
Rose".
</item 2>

<item 3>
Michelle Magorian
Michelle Magorian was born in Portsmouth, Hampshire, and is of Armenian origin. She lived in Singapore and Australia from age seven to nine. As a child she
spent as much time as possible in the King's Theatre in Portsmouth and her ambition was to become an actress. After three years of study at the Rose Bruford
College of Speech and Drama, she spent two years at Marcel Marceau's L'école Internationale de Mime in Paris. From there she launched into a professional acting
career and spent a few years touring all over the country - from Scotland to Devon and then Yorkshire - working in repertory companies, taking any part she
could. Michelle's worst stage part was playing Orinoco in "The Wombles" musical. All this time she had been secretly writing stories. When she was 24 she became
interested in children's books, and decided to write one herself.
</item 3>

<item 4>
Joey Johnson (Days of Our Lives)
Joey Johnson is a fictional character from Days of Our Lives, an American soap opera on the NBC network, currently portrayed by James Lastovic. Introduced in
2008, Joey was created by head writers Dena Higley and Victor Gialanella as the youngest child of supercouple, Steve ``Patch ''Johnson and Kayla Brady (Stephen
Nichols and Mary Beth Evans). The role was originated by siblings Brody and Jonas -- who vacated the role in 2009 when the character was written out. Child
actor, Jadon Wells appeared in the role of Joey on a recurring basis from 2012 to 2014. In 2015, the character was rapidly aged to 16 when Lastovic stepped into
the role. Joey returns having skipped out on boarding school suffering from abandonment issues. It is later revealed that Joey has secretly been conspiring with
Ava Vitali (Tamara Braun) to orchestrate Patch and Kayla's reunion. Unbeknownst to Joey, Ava is his father's ex-lover and has caused quite a bit of trouble for
Kayla and the rest of the Brady family.
</item 4>

<item 5>
Kidnapping of Colleen Stan
In 1996, American rock band Elysian Fields released a song titled ``Jack in the Box ''for their debut studio album, Bleed Your Cedar, which was made available
for purchase that same year. Its lyrical content delves into Stan's experience of being imprisoned by Cameron in the box under the bed he shared with his wife,
and alludes to the power he had over her. The case inspired the name for Richard Ramirez's Texas experimental noise group Black Leather Jesus. In 2012, a short
opera piece composed by Patrik Jarlestam and Jonas Bernander was based on the kidnapping, and premiered in Stockholm, Sweden under the name of Den 4444: e dagen
(The 4444th day). Additionally, the main plot of The Poughkeepsie Tapes (2007) was based on this case. An updated version of Stan's story, Colleen Stan, The
Simple Gifts of Life by Jim Green, was published in 2009. On September 10, 2016, a television movie based on the case titled Girl in the Box premiered on
Lifetime Network; the movie was followed by a two - hour documentary called Colleen Stan: Girl in the Box.
</item 5>

<item 6>
Wilson Phillips
Wilson Phillips is an American vocal group consisting of Carnie Wilson, Wendy Wilson, and Chynna Phillips, the daughters, respectively, of Brian Wilson of The
Beach Boys and of John and Michelle Phillips of The Mamas & the Papas.
</item 6>

<item 7>
Invisible Child
Invisible Child is a 1999 American television drama film starring Rita Wilson as a mother who imagines she has three children when she has only two. Fearing his
wife may be institutionalized because of her delusional disorder, her husband goes along with this charade as though it is perfectly normal. The 10-year-old
daughter assists her father in facilitating the delusion. The youngest child seems to really believe that he has a sister named "Maggie." They hire a nanny who
initially goes along with the family's unusual situation, but she becomes concerned about the effects on the real children and reports the family to child
protective services.
</item 7>

<item 8>
American Idol
Phillips became the winner, beating Sanchez. Prior to the announcement of the winner, season five finalist Ace Young proposed marriage to season three runner-up
Diana DeGarmo on stage – which she accepted.
</item 8>

<item 9>
Henry F. Phillips
Henry Frank Phillips (June 4, 1889 -- April 13, 1958) was a U.S. businessman from Portland, Oregon. The Phillips - head (``crosshead '') screw and screwdriver
are named after him.
</item 9>

<item 10>
List of show business families
Actress / director / singer Phylicia Rashād is the older sister of performer Debbie Allen, who is married to former NBA basketball player, Norm Nixon. Phylicia
Rashād is the former spouse of both Victor Willis, former lead singer of the group Village People, and former NFL football player turned sportscaster, Ahmad
Rashād. Phylicia and Ahmad Rashād are the parents of actress Condola Rashād.
</item 10>
=== END ITEM id=e7ebaac9f63bb93f ===
