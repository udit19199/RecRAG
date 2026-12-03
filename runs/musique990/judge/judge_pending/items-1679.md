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

=== ITEM id=5806c991cbe195e8 ===
Gold sentences and facts:
Sentence 0: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 0.0: Rumors of the discovery of gold were confirmed in March 1848.
  Fact 0.1: Samuel Brannan was a San Francisco newspaper publisher and merchant.
  Fact 0.2: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 0.3: Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 0.4: Brannan shouted 'Gold! Gold! Gold from the American River!'
Sentence 1: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 1.0: Rio Linda High School is located in Rio Linda, Sacramento, CA.
  Fact 1.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 1.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 1.3: Rio Linda High School was formerly part of the Grant Unified School District.
Sentence 2: The climate of the United States varies due to differences in latitude, and a range of geographic features, including mountains and deserts. West of the 100th meridian, much of the US is semi-arid to desert in the far southwestern US, and Mediterranean along the California coast. East of the 100th meridian, the climate is humid continental in the northern areas east through New England, to humid subtropical in the Gulf and South Atlantic regions. Southern Florida is tropical, as is Hawaii and the US Virgin Islands. Higher - elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine. The West Coast areas in coastal Oregon and Washington are oceanic climate. The state of Alaska, on the northwestern corner of the North American continent, is largely subarctic climate, but with a subpolar oceanic climate in the southeast (Alaska Panhandle), southwestern peninsula and Aleutian Islands.
  Fact 2.0: The climate of the United States varies due to differences in latitude and a range of geographic features, including mountains and deserts.
  Fact 2.1: West of the 100th meridian, much of the US is semi-arid to desert in the far southwestern US.
  Fact 2.2: West of the 100th meridian, the California coast has a Mediterranean climate.
  Fact 2.3: East of the 100th meridian, the climate is humid continental in the northern areas east through New England.
  Fact 2.4: East of the 100th meridian, the climate is humid subtropical in the Gulf and South Atlantic regions.
  Fact 2.5: Southern Florida is tropical.
  Fact 2.6: Hawaii is tropical.
  Fact 2.7: The US Virgin Islands are tropical.
  Fact 2.8: Higher-elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine.
  Fact 2.9: The West Coast areas in coastal Oregon and Washington have an oceanic climate.
  Fact 2.10: The state of Alaska, on the northwestern corner of the North American continent, is largely subarctic.
  Fact 2.11: The southeast of Alaska (the Alaska Panhandle), the southwestern peninsula, and the Aleutian Islands have a subpolar oceanic climate.
Sentence 3: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 3.0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr.
  Fact 3.1: Sacramento was founded in 1848.
  Fact 3.2: Sacramento was founded around an embarcadero.
  Fact 3.3: John Sutter, Sr. constructed the embarcadero a few years prior to the founding of Sacramento.
  Fact 3.4: The embarcadero was at the confluence of the American and Sacramento Rivers.

Retrieved items:
<item 1>
Maitland, South Dakota
Maitland, originally called Garden City and sometimes misspelled Midland, is a ghost town in Lawrence County, South Dakota, United States. It was a mining
community that boomed during the Black Hills Gold Rush, but was abandoned by about 1915.
</item 1>

<item 2>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 2>

<item 3>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 3>

<item 4>
Lee Vining, California
Lee Vining (formerly, Leevining, Poverty Flat, and Lakeview) is a census-designated place in Mono County, California, United States. It is located
south-southeast of Bridgeport, at an elevation of 6781 feet (2067 m). Lee Vining is located on the southwest shore of Mono Lake. The population was 222 as of
the 2010 census, down from 250 reported as of 2000 by Mono County. At the previous census (1990) the town population was 398, and at the census before that
(1980) it was 315.
</item 4>

<item 5>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 5>

<item 6>
Howard Mill, California
Howard Mill (also, Howard Mill Station) is a former settlement in Lake County, California. It was located southwest of Three Crossing, at an elevation of 3514
feet (1071 m). Howard Mill still appeared on maps as of 1951.
</item 6>

<item 7>
Wheatland, California
Wheatland is the second-largest city by population in Yuba County, California, United States. The population was 3,456 at the 2010 census, up from 2,275 at the
2000 census. Wheatland is located southeast of Marysville.
</item 7>

<item 8>
United States
The United States of America (USA), commonly known as the United States (U.S.) or America (/ əˈmɛrɪkə /), is a federal republic composed of 50 states, a federal
district, five major self - governing territories, and various possessions. Forty - eight states and the federal district are contiguous and located in North
America between Canada and Mexico. The state of Alaska is in the northwest corner of North America, bordered by Canada to the east and across the Bering Strait
from Russia to the west. The state of Hawaii is an archipelago in the mid-Pacific Ocean. The U.S. territories are scattered about the Pacific Ocean and the
Caribbean Sea, stretching across nine official time zones. The extremely diverse geography, climate and wildlife of the United States make it one of the world's
17 megadiverse countries.
</item 8>

<item 9>
Lemmon Valley, Nevada
Lemmon Valley is a census-designated place (CDP) in Washoe County, Nevada, United States. The population was 5,040 at the 2010 census. It is a northern suburb
of the city of Reno and is part of the Reno–Sparks Metropolitan Statistical Area. Prior to 2010 it was listed by the U.S. Census Bureau as part of the Lemmon
Valley–Golden Valley CDP.
</item 9>

<item 10>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 10>

<item 11>
Mesquite, Nevada
Mesquite is a U.S. city in Clark County, Nevada, adjacent to the Arizona state line and 80 miles (130 km) northeast of Las Vegas on Interstate 15. As of 2015,
the United States Census estimates that the city had a population of 17,496. The city is located in the Virgin River valley adjacent to the Virgin Mountains in
the northeastern part of the Mojave Desert. It is home to a growing retirement community, as well as several casino resorts and golf courses.
</item 11>

<item 12>
Canada–United States border
The Canada -- United States border (French: Frontière entre le Canada et les États - Unis), officially known as the International Boundary, is the longest
international border in the world between two countries. It is shared between Canada and the United States, the second - and fourth - largest countries by area,
respectively. The terrestrial boundary (including portions of maritime boundaries in the Great Lakes, and on the Atlantic, Pacific, and Arctic coasts) is 8,891
kilometres (5,525 mi) long, of which 2,475 kilometres (1,538 mi) is Canada's border with Alaska. Eight Canadian provinces and territories (Yukon, British
Columbia, Alberta, Saskatchewan, Manitoba, Ontario, Quebec, and New Brunswick), and thirteen U.S. states (Alaska, Washington, Idaho, Montana, North Dakota,
Minnesota, Michigan, Ohio, Pennsylvania, New York, Vermont, New Hampshire, and Maine) are located along the border.
</item 12>

<item 13>
Confederate Arizona
Confederate Arizona, commonly referred to as Arizona Territory, and officially the Territory of Arizona, was a territory claimed by the Confederate States of
America during the American Civil War, between 1861 and 1865. Delegates to secession conventions had voted in March 1861 to secede from the New Mexico Territory
and the United States, and seek to join the Confederacy. It consisted of the portion of the New Mexico Territory south of the 34th parallel, including parts of
the modern states of New Mexico and Arizona. Its capital was Mesilla along the southern border. The Confederate territory overlapped the Arizona Territory later
established by the Union government in 1863.
</item 13>

<item 14>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 14>

<item 15>
Cascade City
Cascade City or Cascade was a Canadian Pacific Railway construction era boom town in the Boundary Country of the West Kootenay region of British Columbia,
Canada. Because of its location near the Canada–United States border, it was also called the "Gateway to the Boundary Country".
</item 15>

<item 16>
San Francisco Bay Area
The`` North Bay'' includes Marin, Sonoma, Napa, and Solano counties, and is the largest and least populated subregion. The western counties of Marin and Sonoma
are encased by the Pacific Ocean on the west and the bay on the east, and are characterized by its mountainous and woody terrain. Sonoma and Napa counties are
known internationally for their grape vineyards and wineries, and Solano county to the east, centered around Vallejo, is the fastest growing region in the Bay
Area.
</item 16>

<item 17>
New York City
New York City traces its roots to its 1624 founding as a trading post by colonists of the Dutch Republic and was named New Amsterdam in 1626. The city and its
surroundings came under English control in 1664. New York served as the capital of the United States from 1785 until 1790. It has been the country's largest
city since 1790. The Statue of Liberty greeted millions of immigrants as they came to the Americas by ship in the late 19th and early 20th centuries and is a
globally recognized symbol of the United States and its democracy.
</item 17>

<item 18>
The Oregon Trail: Sketches of Prairie and Rocky-Mountain Life
The Oregon Trail: Sketches of Prairie and Rocky-Mountain Life (also published as The California & Oregon Trail) is a book written by Francis Parkman. It was
originally serialized in twenty-one installments in "Knickerbocker's Magazine" (1847–49) and subsequently published as a book in 1849. The book is a
first-person account of a 2-month summer tour in 1846 of the U.S. states of Nebraska, Wyoming, Colorado, and Kansas. Parkman was 23 at the time. The heart of
the book covers the three weeks Parkman spent hunting buffalo with a band of Oglala Sioux.
</item 18>

<item 19>
Territorial evolution of the United States
Regarding internal borders, while territories could shift wildly in size, once established a state has commonly remained within its borders, barring small
changes due to river shifts. Only four states -- Maine, Kentucky, Vermont, and West Virginia -- have been created from land claimed by another state; all of the
others were created from territories or directly from acquisitions. The last state of the contiguous United States, commonly called the ``lower 48, ''was
admitted in 1912; the fiftieth and most recent state was admitted in 1959.
</item 19>

<item 20>
San Diego
The members of the city council are each elected from single member districts within the city. The mayor and city attorney are elected directly by the voters of
the entire city. The mayor, city attorney, and council members are elected to four-year terms, with a two-term limit. Elections are held on a non-partisan basis
per California state law; nevertheless, most officeholders do identify themselves as either Democrats or Republicans. In 2007, registered Democrats outnumbered
Republicans by about 7 to 6 in the city, and Democrats currently (as of 2015[update]) hold a 5-4 majority in the city council. The current mayor, Kevin
Faulconer, is a Republican.
</item 20>

<item 21>
History of Sacramento, California
The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father,
John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
</item 21>

<item 22>
Upper Town, California
Upper Town is an unincorporated community in Mono County, California. It is located about northeast of Bridgeport, at an elevation of 8061 feet (2457 m).
</item 22>

<item 23>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 23>

<item 24>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 24>

<item 25>
Gold Hill, North Carolina
Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River
and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
</item 25>

<item 26>
New Haven, Connecticut
Previous influxes among ethnic groups have been African-Americans in the postwar era, and Irish, Italian and (to a lesser degree) Slavic peoples in the prewar
period.
</item 26>

<item 27>
Eureka Marsh
Eureka Marsh ("previously known as Palco Marsh") is an area adjacent to Humboldt Bay on the coast of the Pacific Ocean in Humboldt County, California.
</item 27>

<item 28>
Mount Clarence King
Mount Clarence King, located in the Kings Canyon National Park, is named for Clarence King, who worked on the Whitney Survey, the first geological survey of
California. King later became the first chief of the United States Geological Survey.
</item 28>

<item 29>
San Diego
As of the Census of 2010, there were 1,307,402 people living in the city of San Diego. That represents a population increase of just under 7% from the 1,223,400
people, 450,691 households, and 271,315 families reported in 2000. The estimated city population in 2009 was 1,306,300. The population density was 3,771.9
people per square mile (1,456.4/km2). The racial makeup of San Diego was 45.1% White, 6.7% African American, 0.6% Native American, 15.9% Asian (5.9% Filipino,
2.7% Chinese, 2.5% Vietnamese, 1.3% Indian, 1.0% Korean, 0.7% Japanese, 0.4% Laotian, 0.3% Cambodian, 0.1% Thai).
</item 29>

<item 30>
Spanish missions in California
The Spanish missions in California comprise a series of 21 religious outposts or missions established between 1769 and 1833 in today's U.S. State of California.
Founded by Catholic priests of the Franciscan order to evangelize the Native Americans, the missions led to the creation of the New Spain province of Alta
California and were part of the expansion of the Spanish Empire into the most northern and western parts of Spanish North America.
</item 30>

<item 31>
Dolores River
The Dolores River is a tributary of the Colorado River, approximately long, in the U.S. states of Colorado and Utah. The river drains a rugged and arid region
of the Colorado Plateau west of the San Juan Mountains. Its name derives from the Spanish "El Rio de Nuestra Señora de Dolores", River of Our Lady of Sorrows.
The river was explored and possibly named by Juan Maria Antonio Rivera during a 1765 expedition from Santa Fe.
</item 31>

<item 32>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 32>

<item 33>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 33>

<item 34>
Geography of the United States
In central portions of the U.S., tornadoes are more common than anywhere else on Earth and touch down most commonly in the spring and summer. Deadly and
destructive hurricanes occur almost every year along the Atlantic seaboard and the Gulf of Mexico. The Appalachian region and the Midwest experience the worst
floods, though virtually no area in the U.S. is immune to flooding. The Southwest has the worst droughts; one is thought to have lasted over 500 years and to
have hurt Ancestral Pueblo peoples. The West is affected by large wildfires each year.
</item 34>

<item 35>
San Diego
0.5% Pacific Islander (0.2% Guamanian, 0.1% Samoan, 0.1% Native Hawaiian), 12.3% from other races, and 5.1% from two or more races. The ethnic makeup of the
city was 28.8% Hispanic or Latino (of any race); 24.9% of the total population were Mexican American, and 0.6% were Puerto Rican.
</item 35>

<item 36>
Melbourne
The discovery of gold in Victoria in mid 1851 led to the Victorian gold rush, and Melbourne, which served as the major port and provided most services for the
region, experienced rapid growth. Within months, the city's population had increased by nearly three-quarters, from 25,000 to 40,000 inhabitants. Thereafter,
growth was exponential and by 1865, Melbourne had overtaken Sydney as Australia's most populous city. Additionally, Melbourne along with the Victorian regional
cities of Ballarat and Geelong became the wealthiest cities in the world during the Gold Rush era.
</item 36>

<item 37>
Lime Kiln Valley AVA
The Lime Kiln Valley AVA is an American Viticultural Area located in the larger Cienega Valley AVA in San Benito County, California. This appellation spans and
was granted AVA status in 1982. The soil in the region is composed of foundations of limestone and dolomite with sandy, gravelly loam above. The area has a wide
diurnal temperature variation of up to , with daytime temperatures in to range during the summer growing seasons. The AVA is home to old vine Mourvedre
plantings.
</item 37>

<item 38>
51st state
Such a state would have a population of 412,381 (slightly lower than Wyoming's population) and a land area of 911.82 square miles (2,361.6 km2) (slightly
smaller than Rhode Island). American Samoa could possibly be part of such a state, increasing the population to 467,900 and the area to 988.65 square miles
(2,560.6 km2). Radio Australia, in late May 2008, issued signs of Guam and the Northern Mariana Islands becoming one again and becoming the 51st state.
</item 38>

<item 39>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 39>

<item 40>
Snettisham, Juneau
Snettisham is a locale and former populated place in the City and Borough of Juneau, Alaska, United States. Based on the mainland coast of Stephens Passage, it
is southeast of the city of Juneau. The area was named by George Vancouver in 1794; the bay on which Snettisham was located (Port Snettisham) was named for the
town of Snettisham in England. It was established as a gold- and silver-mining camp around 1895, its operations being linked to those in the immediate Juneau
area, and it remained a small harbor village until 1926. The United States Department of the Treasury designated Snettisham as one of several of Alaska's
"special" landing places for vessels carrying "coal, salt, railroad iron, and other like items in bulk". The designation was meant to encourage the construction
of facilities to accommodate these shipments, thus stimulating creation and growth of local businesses.
</item 40>

<item 41>
Mission San Juan Capistrano
Mission San Juan Capistrano Mission San Juan Capistrano Location in California Mission San Juan Capistrano (the US) Show map of California Show map of the US
Show all Location 26801 Ortega Hwy.
</item 41>

<item 42>
Favre Lake (Nevada)
Favre Lake is a glacial tarn in the Ruby Mountains of Elko County, Nevada, United States. It is within the Ruby Mountains Wilderness, which is administered by
the Ruby Mountains Ranger District of the Humboldt-Toiyabe National Forest. The lake is located at the head of Kleckner Canyon, at approximately , and at an
elevation of 9511 feet (2899 m). It has an area of approximately 19 acres (7.7 hectares), and a depth of up to 45 feet (13.7 m). It is one of the sources of
Kleckner Creek, which after exiting the mountains merges with other streams to form the South Fork of the Humboldt River.
</item 42>

<item 43>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 43>

<item 44>
Devil's Slide (California)
Devil's Slide is a coastal promontory in California, United States. It lies on the San Mateo County coast between Pacifica and Montara.
</item 44>

<item 45>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 45>

<item 46>
California
California (/ ˌkælɪˈfɔːrnjə, - niə / (listen) KAL - i - FORN - yə, - FOR - nee - ə) is a state in the Pacific Region of the United States. With 39.3 million
residents, California is the most populous state in the United States and the third most extensive by area. The state capital is Sacramento. The Greater Los
Angeles Area and the San Francisco Bay Area are the nation's second - and fifth-most populous urban regions, with 18.7 million and 8.8 million residents
respectively. Los Angeles is California's most populous city, and the country's second largest after New York City. California also has the nation's most
populous county, Los Angeles County; its largest county by area, San Bernardino County; and its fifth most densely populated county, San Francisco.
</item 46>

<item 47>
Black Hills Gold Rush
The Black Hills Gold Rush took place in Dakota Territory in the United States. It began in 1874 following the Custer Expedition and reached a peak in 1876-77.
</item 47>

<item 48>
Golden Valley, Nevada
Golden Valley is a census-designated place (CDP) in Washoe County, Nevada, United States. The population was 1,556 at the 2010 census. It is a northern suburb
of the city of Reno and is part of the Reno–Sparks Metropolitan Statistical Area. Prior to 2010, it was listed by the U.S. Census Bureau as part of the Lemmon
Valley–Golden Valley CDP.
</item 48>

<item 49>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 49>

<item 50>
Territorial evolution of the United States
Regarding internal borders, while territories could shift wildly in size, once established a state has commonly remained within its borders, barring small
changes due to river shifts. Only four states - Maine, Kentucky, Vermont, and West Virginia - have been created from land claimed by another state; all of the
others were created from territories or directly from acquisitions. The last state of the contiguous United States, commonly called the ``lower 48, ''was
admitted in 1912; the fiftieth and most recent state was admitted in 1959.
</item 50>

<item 51>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 51>

<item 52>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 52>

<item 53>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 53>

<item 54>
Gold Hill Township, Gallatin County, Illinois
Gold Hill Township is one of ten townships in Gallatin County, Illinois, USA. As of the 2010 census, its population was 1,708 and it contained 811 housing
units.
</item 54>

<item 55>
Nicholas Carriger Estate
The Nicholas Carriger Estate (16-acre) is a collection of buildings located in Sonoma, California, United States. The estate consists of three buildings: the
main house built in 1847, a small house, which is a replica of the main house, built in 1860, and a winery, built in 1875. The main house and the Little
Carriger house fall in the architectural Greek revival style. There also is a locally quarried "candy rock" stone small building next to the main house that may
have been used as an ice house. The everflowing Yulupa Spring, which supplied water to the houses and is still flowing, is a short walk along a hillside pathway
from the main house. In 1979 the estate was designated a California Historical Landmark, and in 2001, it was added to the National Register of Historic Places.
</item 55>

<item 56>
El Granada, California
El Granada is a census-designated place (CDP) in the coastal area of northern San Mateo County, California, United States. The population was 5,467 at the 2010
census.
</item 56>

<item 57>
San Diego
In May 1769, Gaspar de Portolà established the Fort Presidio of San Diego on a hill near the San Diego River. It was the first settlement by Europeans in what
is now the state of California. In July of the same year, Mission San Diego de Alcalá was founded by Franciscan friars under Junípero Serra. By 1797, the
mission boasted the largest native population in Alta California, with over 1,400 neophytes living in and around the mission proper. Mission San Diego was the
southern anchor in California of the historic mission trail El Camino Real. Both the Presidio and the Mission are National Historic Landmarks.
</item 57>

<item 58>
New York City
The City of New York, often called New York City or simply New York, is the most populous city in the United States. With an estimated 2017 population of
8,622,698 distributed over a land area of about 302.6 square miles (784 km), New York City is also the most densely populated major city in the United States.
Located at the southern tip of the state of New York, the city is the center of the New York metropolitan area, the largest metropolitan area in the world by
urban landmass and one of the world's most populous metacities, with an estimated 20.3 million people in its 2017 Metropolitan Statistical Area and 23.7 million
residents in its Combined Statistical Area. A global power city, New York City has been described as the cultural, financial, and media capital of the world,
and exerts a significant impact upon commerce, entertainment, research, technology, education, politics, tourism, and sports. The city's fast pace defines the
term New York minute. Home to the headquarters of the United Nations, New York is an important center for international diplomacy.
</item 58>

<item 59>
Maxwell Land Grant
The Maxwell Land Grant, also known as the Beaubien-Miranda Land Grant, was a Mexican land grant in Colfax County, New Mexico and part of adjoining Las Animas
County, Colorado. This 1841 land grant was one of the largest contiguous private landholdings in the history of the United States. The New Mexico towns of
Cimarron, Colfax, Dawson, Elizabethtown, French, Lynn, Maxwell, Miami, Raton, Rayado, Springer, Ute Park and Vermejo Park, came to be located within the grant,
as well as numerous other towns that are now ghost towns.
</item 59>

<item 60>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 60>

<item 61>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 61>

<item 62>
Climate of California
During the cooler winter months (October -- March), the Coachella Valley regularly has the warmest winter temperatures out of any place west of the Rocky
Mountains. East Los Angeles, the Gateway Cities, and parts of the San Gabriel Valley average the warmest winter high temps (72 ° F, 22 ° C) in all of the
western U.S., and Santa Monica averages the warmest winter lows (52 ° F, 11 ° C) in all of the western U.S. Palm Springs, a city in the Coachella Valley,
averages high / low / mean temperatures of 75 ° F / 50 ° F / 63 ° F, (24 ° C / 10 ° C / 17 ° C) respectively during the period of cooler weather from November
to April.
</item 62>

<item 63>
Salmita Mine
The Salmita Mine was a gold producer in the Northwest Territories, Canada during 1983 to 1987. The deposit was first discovered in 1945 and underground
exploration was carried out in 1951-1952. It was reactivated for exploration by Giant Yellowknife Mines Limited in 1975 and entered production in 1983. They
used the old camp and milling plant of the abandoned Tundra Mine, located a few kilometres to the south. The mine produced 179,906 troy ounces (5596 kg) of gold
from the milling of 238,177 tons of ore.
</item 63>

<item 64>
Geography of the United States
The United States shares land borders with Canada (to the north) and Mexico (to the south), and a territorial water border with Russia in the northwest, and two
territorial water borders in the southeast between Florida and Cuba, and Florida and the Bahamas. The contiguous forty-eight states are otherwise bounded by the
Pacific Ocean on the west, the Atlantic Ocean on the east, and the Gulf of Mexico to the southeast. Alaska borders the Pacific Ocean to the south, the Bering
Strait to the west, and the Arctic Ocean to the north, while Hawaii lies far to the southwest of the mainland in the Pacific Ocean.
</item 64>

<item 65>
Gadsden, Arizona
Gadsden is a census-designated place (CDP) in Yuma County, Arizona, United States. The population was 953 at the 2000 census. It is part of the Yuma
Metropolitan Statistical Area.
</item 65>

<item 66>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 66>

<item 67>
Ramsey Crossing, California
Ramsey Crossing is an unincorporated community in Placer County, California. Ramsey Crossing is located in Long Canyon, north of Devil Peak. It lies at an
elevation of 3681 feet (1122 m).
</item 67>

<item 68>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 68>

<item 69>
Mission San Francisco de Asís
Mission San Francisco de Asís, or Mission Dolores, is the oldest surviving structure in San Francisco and the sixth religious settlement established as part of
the California chain of missions. The Mission was founded on October 9, 1776, by Lieutenant José Joaquin Moraga and Francisco Palóu (a companion of Junípero
Serra), both members of the de Anza Expedition, which had been charged with bringing Spanish settlers to Alta (upper) California, and evangelizing the local
Natives, the Ohlone. Some of the Mission's buildings have been turned into business including a print shop, and several saloons.
</item 69>

<item 70>
United States
The United States of America (USA), commonly known as the United States (U.S.) or America, is a federal republic composed of 50 states, a federal district, five
major self - governing territories, and various possessions. At 3.8 million square miles (9.8 million km) and with over 325 million people, the United States is
the world's third - or fourth - largest country by total area and the third-most populous. The capital is Washington, D.C., and the largest city by population
is New York City. Forty - eight states and the capital's federal district are contiguous and located in North America between Canada and Mexico. The state of
Alaska is in the northwest corner of North America, bordered by Canada to the east and across the Bering Strait from Russia to the west. The state of Hawaii is
an archipelago in the mid-Pacific Ocean. The U.S. territories are scattered about the Pacific Ocean and the Caribbean Sea, stretching across nine official time
zones. The extremely diverse geography, climate, and wildlife of the United States make it one of the world's 17 megadiverse countries.
</item 70>

<item 71>
California Golden Seals
The California Golden Seals were a team in the National Hockey League (NHL) from 1967 to 1976. Initially named California Seals, the team was renamed Oakland
Seals partway through the 1967 -- 68 season (on December 8, 1967), and then to California Golden Seals in 1970. The Seals were one of six teams added to the
league as part of the 1967 NHL expansion. Based in Oakland, California, they played their home games at the Oakland -- Alameda County Coliseum Arena. However,
the Seals were never successful at the gate, and eventually moved to Cleveland to become the Cleveland Barons in 1976.
</item 71>

<item 72>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 72>

<item 73>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 73>

<item 74>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 74>

<item 75>
Geography of the United States
The Great Basin and Columbia Plateau (the Intermontane Plateaus) are arid or semiarid regions that lie in the rain shadow of the Cascades and Sierra Nevada.
Precipitation averages less than 15 inches (38 cm). The Southwest is a hot desert, with temperatures exceeding 100 °F (37.8 °C) for several weeks at a time in
summer. The Southwest and the Great Basin are also affected by the monsoon from the Gulf of California from July to September, which brings localized but often
severe thunderstorms to the region.
</item 75>

<item 76>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 76>

<item 77>
Dillon Beach, California
Dillon Beach is a census-designated place (CDP) in Marin County, California, United States. Dillon Beach is located west of Tomales, at an elevation of 89 feet
(27 m). The population was 283 at the 2010 census. Dillon Beach was named after the founder, George Dillon, who settled there in 1858. The area includes a
public access beach, as well as a private beach resort, the only private beach in California.
</item 77>

<item 78>
Henry Haight
Henry Haight (1820–1869) was an American exchange banker and pioneer. He was the manager of the Banking House of Page, Bacon & Co. in San Francisco during the
California gold rush era.
</item 78>

<item 79>
Olive
Olives are not native to the Americas. Spanish colonists brought the olive to the New World, where its cultivation prospered in present - day Peru and Chile.
The first seedlings from Spain were planted in Lima by Antonio de Rivera in 1560. Olive tree cultivation quickly spread along the valleys of South America's dry
Pacific coast where the climate was similar to the Mediterranean. Spanish missionaries established the tree in the 18th century in California. It was first
cultivated at Mission San Diego de Alcalá in 1769 or later around 1795. Orchards were started at other missions, but in 1838, an inspection found only two olive
orchards in California. Cultivation for oil gradually became a highly successful commercial venture from the 1860s onward. In Japan, the first successful
planting of olive trees happened in 1908 on Shodo Island, which became the cradle of olive cultivation. An estimated 865 million olive trees are in the world
today (as of 2005), and the vast majority of these are found in Mediterranean countries, with traditionally marginal areas accounting for no more than 25% of
olive - planted area and 10% of oil production.
</item 79>

<item 80>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 80>

<item 81>
Climate of the United States
The climate of the United States varies due to differences in latitude, and a range of geographic features, including mountains and deserts. West of the 100th
meridian, much of the US is semi-arid to desert in the far southwestern US, and Mediterranean along the California coast. East of the 100th meridian, the
climate is humid continental in the northern areas east through New England, to humid subtropical in the Gulf and South Atlantic regions. Southern Florida is
tropical, as is Hawaii and the US Virgin Islands. Higher - elevation areas of the Rocky Mountains, the Wasatch, Sierra Nevada, and Cascade Range are alpine. The
West Coast areas in coastal Oregon and Washington are oceanic climate. The state of Alaska, on the northwestern corner of the North American continent, is
largely subarctic climate, but with a subpolar oceanic climate in the southeast (Alaska Panhandle), southwestern peninsula and Aleutian Islands.
</item 81>

<item 82>
Spring Mountain District AVA
The Spring Mountain District AVA is an American Viticultural Area located in the Napa Valley AVA in California. Spring Mountain District AVA was officially
established as an American Viticulture Area in 1993. Encompassed within its bounds are about , of which about are planted to vineyards. Given the small crop
yields on hillsides, the region represents less than 2% of Napa Valley wine. Currently the region has just over 30 winegrowers.
</item 82>

<item 83>
Los Alamos, California
Los Alamos (Spanish for "The Cottonwoods") is a census-designated place (CDP) in Santa Barbara County, California, United States. Although located in the Los
Alamos Valley, the town of Los Alamos is usually considered to be a part of the Santa Ynez Valley community. Los Alamos is also connected to other cities
Vandenberg AFB, Lompoc, Buellton, Solvang, and other Santa Barbara County cities. It is northwest of Los Angeles and south of San Francisco. The population was
1,890 at the 2010 census, up from 1,372 at the 2000 census.
</item 83>

<item 84>
Race and ethnicity in the United States Census
President Franklin D. Roosevelt promoted a "good neighbor" policy that sought better relations with Mexico. In 1935 a federal judge ruled that three Mexican
immigrants were ineligible for citizenship because they were not white, as required by federal law. Mexico protested, and Roosevelt decided to circumvent the
decision and make sure the federal government treated Hispanics as white. The State Department, the Census Bureau, the Labor Department, and other government
agencies therefore made sure to uniformly classify people of Mexican descent as white. This policy encouraged the League of United Latin American Citizens in
its quest to minimize discrimination by asserting their whiteness.
</item 84>

<item 85>
San Francisco Bay Area
The ``East Bay ''is the densest region of the Bay Area outside of San Francisco and includes cities and towns in Alameda and Contra Costa counties, centered
around Oakland. As one of the larger subregions, the East Bay includes a variety of enclaves, including the suburban Tri-Valley area and the highly urban
western part of the subregion that runs alongside the bay. The`` Peninsula'' subregion includes the cities and towns on the San Francisco Peninsula, excluding
the titular city of San Francisco. Its eastern half, which runs alongside the Bay, is highly populated while its less populated western coast traces the
coastline of the Pacific Ocean and is known for its open space and hiking trails. Roughly coinciding with the borders of San Mateo county, it also includes the
northwestern Santa Clara county cities of Palo Alto, Mountain View, and Los Altos. The ``South Bay ''includes all of the rest of the cities in Santa Clara
county, centered around San Jose, the largest city in Northern California. It is roughly synonymous with Silicon Valley due to its high concentration of tech
companies, although the industry also has a significant presence in the rest of the Bay Area.
</item 85>

<item 86>
Canada–United States border
The Canada -- United States border (French: Frontière entre le Canada et les États - Unis), officially known as the International Boundary (French: Frontière
internationale), is the longest international border in the world between two countries. It is shared between Canada and the United States, the second - and
fourth - largest countries by area, respectively. The terrestrial boundary (including portions of maritime boundaries in the Great Lakes, and on the Atlantic,
Pacific, and Arctic coasts) is 8,891 kilometres (5,525 mi) long, of which 2,475 kilometres (1,538 mi) is Canada's border with Alaska. Eight Canadian provinces
and territories (Yukon, British Columbia, Alberta, Saskatchewan, Manitoba, Ontario, Quebec, and New Brunswick), and thirteen U.S. states (Alaska, Washington,
Idaho, Montana, North Dakota, Minnesota, Michigan, Ohio, Pennsylvania, New York, Vermont, New Hampshire, and Maine) are located along the border.
</item 86>

<item 87>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 87>

<item 88>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 88>

<item 89>
Aniak River
Aniak is a Yup'ik word meaning "the place where it comes out," which refers to the mouth of the Aniak River. This river played a role in the Placer Gold Rush of
1900–01, when prospectors from Nome rushed to the Kuskokwim River Delta after hearing of discoveries along the "Yellow River", later believed to be the Aniak
River because of the yellow tint from silt carried from headwater streams.
</item 89>

<item 90>
Somes Bar, California
Somes Bar or Sommes Bar, is an unincorporated community in Siskiyou County, California, United States. Somes Bar is located on the Salmon River northwest of
Forks of Salmon. Somes Bar has a post office with ZIP code 95568, which opened in 1875. Somes Bar is named after George Somes, who found gold in the area in
1850. It was first located within Klamath County, California until it was absorbed by Siskiyou County when Klamath County was dissolved.
</item 90>

<item 91>
Penryn, California
Penryn (Washo: pénwin ) is a census-designated place in Placer County, California, in the United States. Geographic location is . Penryn is located northeast of
Rocklin. The community's ZIP code is 95663 and the area code 916. The population was 831 at the 2010 census.
</item 91>

<item 92>
Gold Creek, Idaho
Gold Creek is an unincorporated community in Shoshone County, Idaho, United States. Gold Creek is located on the St. Joe River southeast of Wallace.
</item 92>

<item 93>
West Coast of the United States
As of the 2010 Census, the estimated population of the Census Bureau's Pacific Region was approximately 47.8 million (56.9 million if Nevada and Arizona are
included) -- about 15.3% (18.2% with Nevada and Arizona) of US population. The largest city on the west coast of the United States is Los Angeles.
</item 93>

<item 94>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 94>

<item 95>
New York City
The City of New York, often called New York City (NYC) or simply New York, is the most populous city in the United States. With an estimated 2017 population of
8,622,698 distributed over a land area of about 302.6 square miles (784 km), New York City is also the most densely populated major city in the United States.
Located at the southern tip of the state of New York, the city is the center of the New York metropolitan area, the largest metropolitan area in the world by
urban landmass and one of the world's most populous megacities, with an estimated 20,320,876 people in its 2017 Metropolitan Statistical Area and 23,876,155
residents in its Combined Statistical Area. A global power city, New York City has been described as the cultural, financial, and media capital of the world,
and exerts a significant impact upon commerce, entertainment, research, technology, education, politics, tourism, and sports. The city's fast pace defines the
term New York minute. Home to the headquarters of the United Nations, New York is an important center for international diplomacy.
</item 95>

<item 96>
Mexican Cession
The Mexican Cession of 1848 is a historical name in the United States for the region of the modern day southwestern United States that Mexico ceded to the U.S.
in the Treaty of Guadalupe Hidalgo in 1848. It had not been part of the areas east of the Rio Grande which had been claimed by the Republic of Texas, though the
Texas annexation resolution two years earlier had not specified the southern and western boundary of Texas. The Mexican Cession (529,000 sq. miles) was the
third largest acquisition of territory in US history. The largest was the Louisiana Purchase, with some 827,000 sq. miles, followed by the acquisition of Alaska
(about 586,000 sq. miles).
</item 96>

<item 97>
Yuma, Colorado
The City of Yuma is a Home Rule Municipality that is the most populous city in Yuma County, Colorado, United States. The population was 3,524 at the 2010
census.
</item 97>

<item 98>
Fresno, California
The population of Fresno grew from a 1960 census population of 134,000 to a 2000 census population of 428,000. With a census - estimated 2017 population of
527,438, Fresno is the fifth-most populous city in California, the most populous city in the Central Valley, the most populous inland city in California, and
the 34th-most populous city in the nation.
</item 98>

<item 99>
Mediterranean climate
A Mediterranean climate / ˌmɛdɪtəˈreɪniən / or dry summer climate, is the climate typical of areas in the Mediterranean Basin. The Mediterranean climate is
usually characterized by rainy winters and dry, warm to hot summers. While the climate receives its name from the Mediterranean Sea, an area where this climate
is commonplace, it is also present in other areas of the planet, although with variations in the distribution of temperatures. In addition to the Mediterranean
Basin, the climate is also found in most of California in the United States, in extreme southwestern British Columbia in Canada, in parts of Western and South
Australia, in southwestern South Africa, sections of Western and Central Asia, and in Central Chile.
</item 99>

<item 100>
New York City
Throughout its history, the city has been a major port of entry for immigrants into the United States; more than 12 million European immigrants were received at
Ellis Island between 1892 and 1924. The term "melting pot" was first coined to describe densely populated immigrant neighborhoods on the Lower East Side. By
1900, Germans constituted the largest immigrant group, followed by the Irish, Jews, and Italians. In 1940, whites represented 92% of the city's population.
</item 100>
=== END ITEM id=5806c991cbe195e8 ===
