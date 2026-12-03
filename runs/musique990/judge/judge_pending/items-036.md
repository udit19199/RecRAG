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

=== ITEM id=49d819abdb7438ce ===
Gold sentences and facts:
Sentence 0: A variety of industries benefit from hunting and support hunting on economic grounds. In Tanzania, it is estimated that a safari hunter spends fifty to one hundred times that of the average ecotourist. While the average photo tourist may seek luxury accommodation, the average safari hunter generally stays in tented camps. Safari hunters are also more likely to use remote areas, uninviting to the typical ecotourist. Advocates argue that these hunters allow for anti-poaching activities and revenue for local communities.[citation needed]
  Fact 0.0: A variety of industries benefit from hunting.
  Fact 0.1: A variety of industries support hunting on economic grounds.
  Fact 0.2: In Tanzania, it is estimated that a safari hunter spends fifty to one hundred times that of the average ecotourist.
  Fact 0.3: While the average photo tourist may seek luxury accommodation, the average safari hunter generally stays in tented camps.
  Fact 0.4: Safari hunters are more likely to use remote areas, which are uninviting to the typical ecotourist.
  Fact 0.5: Advocates argue that safari hunters allow for anti-poaching activities.
  Fact 0.6: Advocates argue that safari hunters provide revenue for local communities.
Sentence 1: Ruaha National Park is the largest national park in Tanzania. The addition of the Usangu Game Reserve and other important wetlands to the park in 2008 increased its size to about 20,226 square kilometres (7,809 sq mi), making it the largest park in Tanzania and East Africa.
  Fact 1.0: Ruaha National Park is the largest national park in Tanzania.
  Fact 1.1: The addition of the Usangu Game Reserve and other important wetlands to Ruaha National Park in 2008 increased its size to about 20,226 square kilometres (7,809 sq mi).
  Fact 1.2: Ruaha National Park is the largest park in Tanzania and East Africa.

Retrieved items:
<item 1>
Sam Houston National Forest
The Sam Houston National Forest, one of four National Forests in Texas, is located 50 miles north of Houston. The forest is administered together with the other
three United States National Forests and two National Grasslands located entirely in Texas, from common offices in Lufkin, Texas. The units include Angelina,
Davy Crockett, Sabine, and Sam Houston National Forests, plus Caddo National Grassland and Lyndon B. Johnson National Grassland. There are local ranger district
offices located in New Waverly.
</item 1>

<item 2>
Montana
Montana has a larger Native American population numerically and percentage-wise than most U.S. states. Although the state ranked 45th in population (according
to the 2010 U.S. Census), it ranked 19th in total native people population. Native people constituted 6.5 percent of the state's total population, the sixth
highest percentage of all 50 states. Montana has three counties in which Native Americans are a majority: Big Horn, Glacier, and Roosevelt. Other counties with
large Native American populations include Blaine, Cascade, Hill, Missoula, and Yellowstone counties. The state's Native American population grew by 27.9 percent
between 1980 and 1990 (at a time when Montana's entire population rose just 1.6 percent), and by 18.5 percent between 2000 and 2010. As of 2009, almost
two-thirds of Native Americans in the state live in urban areas.
</item 2>

<item 3>
List of national parks of the United States
Twenty - eight states have national parks, as do the territories of American Samoa and the United States Virgin Islands. California has the most (nine),
followed by Alaska (eight), Utah (five), and Colorado (four). The largest national park is Wrangell -- St. Elias in Alaska: at over 8 million acres (32,375 km),
it is larger than each of the nine smallest states. The next three largest parks are also in Alaska. The smallest park is Gateway Arch National Park, Missouri,
at approximately 192.83 acres (0.7804 km). The total area protected by national parks is approximately 52.2 million acres (211,000 km), for an average of 870
thousand acres (3,500 km) but a median of only 229 thousand acres (930 km).
</item 3>

<item 4>
Mount Igikpak
Mount Igikpak is the highest peak in the Schwatka Mountains region of the Brooks Range. It is also the tallest mountain in Gates of the Arctic National Park,
located in the US state of Alaska. Some sources list the height of its summit at 8,510'. Mount Igikpak is in the south central part of the national park, very
close to the source of the Noatak River and not far from the Arrigetch Peaks.
</item 4>

<item 5>
State fair
The largest attendance at a state fair in the USA is in Texas attracting an estimated 2,000,000 people annually. The largest average per day attendance is at
the Minnesota State Fair averaging just under 200,000 people per day.
</item 5>

<item 6>
Endangered Species Act of 1973
It authorized the Secretary of the Interior to list endangered domestic fish and wildlife and allowed the United States Fish and Wildlife Service to spend up to
$15 million per year to buy habitats for listed species. It also directed federal land agencies to preserve habitat on their lands. The Act also consolidated
and even expanded authority for the Secretary of the Interior to manage and administer the National Wildlife Refuge System. Other public agencies were
encouraged, but not required, to protect species. The act did not address the commerce in endangered species and parts.
</item 6>

<item 7>
National parks and nature reserves of Israel
National parks of Israel are declared historic sites or nature reserves, which are mostly operated and maintained by the National Nature and Parks Authority. As
of 2015, Israel maintains more than 400 nature reserves that protect 2,500 species of indigenous wild plants, 20 species of fish, 400 species of birds and 70
species of mammals.
</item 7>

<item 8>
Eritrea
Lions are said to inhabit the mountains of the Gash-Barka Region. There is also a small population of elephants that roam in some parts of the country. Dik-diks
can also be found in many areas. The endangered African wild ass can be seen in Denakalia Region. Other local wildlife include bushbucks, duikers, greater
kudus, klipspringers, African leopards, oryxs and crocodiles., The spotted hyena is widespread and fairly common. Between 1955 and 2001 there were no reported
sightings of elephant herds, and they are thought to have fallen victim to the war of independence. In December 2001 a herd of about 30, including 10 juveniles,
was observed in the vicinity of the Gash River. The elephants seemed to have formed a symbiotic relationship with olive baboons, with the baboons using the
water holes dug by the elephants, while the elephants use the tree-top baboons as an early warning system.
</item 8>

<item 9>
Hunting
A variety of industries benefit from hunting and support hunting on economic grounds. In Tanzania, it is estimated that a safari hunter spends fifty to one
hundred times that of the average ecotourist. While the average photo tourist may seek luxury accommodation, the average safari hunter generally stays in tented
camps. Safari hunters are also more likely to use remote areas, uninviting to the typical ecotourist. Advocates argue that these hunters allow for anti-poaching
activities and revenue for local communities.[citation needed]
</item 9>

<item 10>
Amazon rainforest
Wet tropical forests are the most species-rich biome, and tropical forests in the Americas are consistently more species rich than the wet forests in Africa and
Asia. As the largest tract of tropical rainforest in the Americas, the Amazonian rainforests have unparalleled biodiversity. One in ten known species in the
world lives in the Amazon rainforest. This constitutes the largest collection of living plants and animal species in the world.
</item 10>

<item 11>
New York City
In its 2013 ParkScore ranking, The Trust for Public Land reported that the park system in New York City was the second best park system among the 50 most
populous U.S. cities, behind the park system of Minneapolis. ParkScore ranks urban park systems by a formula that analyzes median park size, park acres as
percent of city area, the percent of city residents within a half-mile of a park, spending of park services per resident, and the number of playgrounds per
10,000 residents.
</item 11>

<item 12>
Ruaha National Park
Ruaha National Park is the largest national park in Tanzania. The addition of the Usangu Game Reserve and other important wetlands to the park in 2008 increased
its size to about 20,226 square kilometres (7,809 sq mi), making it the largest park in Tanzania and East Africa.
</item 12>

<item 13>
Tennessee
In 2013 tourism within the state from local citizens accounted for 39.9% of tourists, the second highest originating location for tourists to Tennessee is the
state of Georgia, accounting for 8.4% of tourists.:17 Forty-four percent of stays in the state were "day trips", 25% stayed one night, 15% stayed two nights,
and 11% stayed 4 or more nights. The average stay was 2.16 nights, compared to 2.03 nights for the US as a whole.:40 The average person spent $118 per day: 29%
on transportation, 24% on food, 17% on accommodation, and 28% on shopping and entertainment.:44
</item 13>

<item 14>
Yala National Park
Yala (යාල) National Park is the most visited and second largest national park in Sri Lanka, bordering the Indian Ocean. The park consists of five blocks, two of
which are now open to the public, and also adjoining parks. The blocks have individual names such as, Ruhuna National Park (Block 1), and Kumana National Park
or 'Yala East' for the adjoining area. It is situated in the southeast region of the country, and lies in Southern Province and Uva Province. The park covers
979 square kilometres (378 sq mi) and is located about 300 kilometres (190 mi) from Colombo. Yala was designated as a wildlife sanctuary in 1900, and, along
with Wilpattu was one of the first two national parks in Sri Lanka, having been designated in 1938. The park is best known for its variety of wild animals. It
is important for the conservation of Sri Lankan elephants, Sri Lankan leopards and aquatic birds.
</item 14>

<item 15>
Gates of the Arctic National Park and Preserve
Gates of the Arctic National Park and Preserve is a U.S. National Park in Alaska. It is the northernmost national park in the U.S. (the entirety of the park
lies north of the Arctic Circle) and the second largest at 8,472,506 acres (3,428,702 ha) (34,287 km2), slightly larger in area than Belgium. The park consists
primarily of portions of the Brooks Range of mountains. It was first protected as a U.S. National Monument on December 1, 1978, before becoming a national park
and preserve two years later in 1980 upon passage of the Alaska National Interest Lands Conservation Act. A large part of the park is protected in the Gates of
the Arctic Wilderness which covers 7,167,192 acres (2,900,460 ha). The wilderness area adjoins the Noatak Wilderness Area and together they form the largest
contiguous wilderness in the United States.
</item 15>

<item 16>
Portugal
Boars were found recently roaming at night inside large urban areas, like in Setubal. Protected areas of Portugal include one national park (Portuguese: Parque
Nacional), 12 natural parks (Portuguese: Parque Natural), nine natural reserves (Portuguese: Reserva Natural), five natural monuments (Portuguese: Monumento
Natural), and seven protected landscapes (Portuguese: Paisagem Protegida), which include the Parque Nacional da Peneda-Gerês, the Parque Natural da Serra da
Estrela and the Paul d'Arzila.
</item 16>

<item 17>
Katavi National Park
Katavi National Park is a Tanzanian national park created in 1974 and is located in Katavi Region, Tanzania. It is a very remote park that is less frequently
visited than other Tanzanian national parks. The park is approximately in area, which makes it the third largest national park in Tanzania. The park encompasses
the Katuma River and the seasonal Lake Katavi and Lake Chada floodplains.
</item 17>

<item 18>
Congaree National Park
Congaree National Park is a American national park in central South Carolina. The park received its official designation in 2003 as the culmination of a
grassroots campaign that began in 1969. The park preserves the largest tract of old growth bottomland hardwood forest left in the United States. The lush trees
growing in its floodplain forest are some of the tallest in the eastern United States, forming one of the highest temperate deciduous forest canopies remaining
in the world. The Congaree River flows through the park. About are designated as a wilderness area.
</item 18>

<item 19>
Gir National Park
Among the smaller mammals, porcupine and hare are common, but the pangolin is rare. The reptiles are represented by the mugger crocodile, tortoise and monitor
lizard which inhabit the sanctuary's bodies of water. Snakes are found in the bush and forest. Pythons are sighted at times along the stream banks. Gir has been
used by the Gujarat State Forest Department which formed the Indian Crocodile Conservation Project in 1977 and released close to 1000 marsh crocodiles into Lake
Kamaleshwar and other small bodies of water in and around Gir.
</item 19>

<item 20>
Tonto Natural Bridge
Tonto Natural Bridge is a natural arch in Arizona, United States, that is believed to be the largest natural travertine bridge in the world. The area
surrounding the bridge has been made into a state park called Tonto Natural Bridge State Park, which is located off State Route 87, just north of Payson. Tonto
Natural Bridge stands over a tunnel that measures at its widest point and reaches a height of .
</item 20>
=== END ITEM id=49d819abdb7438ce ===

=== ITEM id=3c67d5c8e04b4b3d ===
Gold sentences and facts:
Sentence 0: Ocala (/ oʊ ˈkælə / oh - KAL - ə) is a city located in Northern Florida. As of the 2013 census, its population, estimated by the United States Census Bureau, was 57,468, making it the 45th most populated city in Florida.
  Fact 0.0: Ocala is pronounced oh-KAL-ə.
  Fact 0.1: Ocala is a city located in Northern Florida.
  Fact 0.2: As of the 2013 census, Ocala's population, estimated by the United States Census Bureau, was 57,468.
  Fact 0.3: Ocala is the 45th most populated city in Florida.
Sentence 1: Born in Ocala, Florida, Meffert graduated from Ocala High School. He then received his bachelor's degree from Florida State University and his law degree from the Florida State University College of Law. He served as an assistant attorney general of Florida and then practiced law. In 1977, Meffert served as Mayor of Ocala, Florida and was a Democrat. From 1980 to 1988, he served in the Florida House of Representatives. Meffert worked as a lobbyist and then was appointed executive director of the Florida State Boxing Commission. Meffert died in Salt Springs, Florida in 2014. He had recently been diagnosed with amyotrophic lateral sclerosis (ALS).
  Fact 1.0: Meffert was born in Ocala, Florida.
  Fact 1.1: Meffert graduated from Ocala High School.
  Fact 1.2: Meffert received his bachelor's degree from Florida State University.
  Fact 1.3: Meffert received his law degree from the Florida State University College of Law.
  Fact 1.4: Meffert served as an assistant attorney general of Florida.
  Fact 1.5: Meffert then practiced law.
  Fact 1.6: In 1977, Meffert served as Mayor of Ocala, Florida.
  Fact 1.7: Meffert was a Democrat.
  Fact 1.8: From 1980 to 1988, Meffert served in the Florida House of Representatives.
  Fact 1.9: Meffert worked as a lobbyist.
  Fact 1.10: Meffert was then appointed executive director of the Florida State Boxing Commission.
  Fact 1.11: Meffert died in Salt Springs, Florida in 2014.
  Fact 1.12: Meffert had recently been diagnosed with amyotrophic lateral sclerosis (ALS).

Retrieved items:
<item 1>
WMEZ
WMEZ is a soft rock radio station in the Pensacola, Florida, market owned by Cumulus Media Inc. through licensee Cumulus Licensing LLC. It broadcasts an adult
contemporary format using the name "Today's Soft Rock 94.1" on FM frequency 94.1 MHz. Its studios are in Pensacola and its transmitter is near Robertsdale,
Alabama.
</item 1>

<item 2>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 2>

<item 3>
Mary Hicks
Mary Hicks is a professor Emeritus at Florida State University, Tallahassee, Florida. Mary Ward Hicks taught at Florida State University for 30 years in the
Interdivisional Program of Marriage and the Family. Before coming to Florida State University in 1973, Hicks received the award of “Outstanding Educator of
America” in 1972. In 1974, in St. Louis, Hicks received the Ernest G. Osborne Teaching Award. Educated at the University of Idaho and the University of
California, Hicks received her PhD in Child Development from Pennsylvania State University.
</item 3>

<item 4>
Florida
Florida i/ˈflɒrɪdə/ (Spanish for "flowery land") is a state located in the southeastern region of the United States. The state is bordered to the west by the
Gulf of Mexico, to the north by Alabama and Georgia, to the east by the Atlantic Ocean, and to the south by the Straits of Florida and the sovereign state of
Cuba. Florida is the 22nd most extensive, the 3rd most populous, and the 8th most densely populated of the United States. Jacksonville is the most populous city
in Florida, and the largest city by area in the contiguous United States. The Miami metropolitan area is the eighth-largest metropolitan area in the United
States. Tallahassee is the state capital.
</item 4>

<item 5>
List of counties in Florida
There are 67 counties in the state of Florida. It became a territory of the U.S. in 1821 with two counties complementing the provincial divisions retained as a
Spanish territory: Escambia to the west and St. Johns to the east, divided by the Suwannee River. All of the other counties were apportioned from these two
original counties. Florida became the 27th U.S. state in 1845, and its last county was created in 1925 with the formation of Gilchrist County from a segment of
Alachua County. Florida's counties are subdivisions of the state government. In 1968, counties gained the power to develop their own charters. All but two of
Florida's county seats are incorporated municipalities. The exceptions are Crawfordville, county seat of rural Wakulla County, and East Naples, located outside
Naples city limits in Collier County.
</item 5>

<item 6>
Technical Education Center Osceola
The Technical Education Center Osceola (TECO) is an institution in unincorporated Osceola County, Florida, United States designed to train individuals for
entry-level employment and to improve current job skills for employed students. In August 1999 the "Professional And Technical High School (PATHS)" opened on
TECO’s Central Florida campus. PATHS allows high school students from all over the Osceola County School District to take advantage of TECO’s technical
programs.
</item 6>

<item 7>
Kissimmee Prairie Preserve State Park
Kissimmee Prairie Preserve State Park is a Florida state park, located approximately 25 miles north of Okeechobee, off US 441.
</item 7>

<item 8>
Vero Beach, Florida
City of Vero Beach, Florida City Nickname (s): Hibiscus City Motto (s): Where the Tropics Begin Location in Indian River County and the state of Florida Vero
Beach Location in the United States Vero Beach Vero Beach (the US) Show map of Florida Show map of the US Show all Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿
27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿ 27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Country United States State
Florida County Indian River Settled 1870 Incorporated (Vero) 1919 Incorporated (Vero Beach) 1925 Government Type Commission - Manager Area City 13.34 sq mi
(34.56 km) Land 11.44 sq mi (29.63 km) Water 1.91 sq mi (4.93 km) 14.
</item 8>

<item 9>
Mexico Beach, Florida
Mexico Beach is a city in Bay County, Florida, United States. It is located southeast of Panama City. The population was 1,072 at the 2010 census. The community
was extensively damaged by Hurricane Michael on October 10, 2018. The Federal Emergency Management Agency (FEMA) declared the community "wiped out" in the
aftermath of the hurricane's devastating impact.
</item 9>

<item 10>
Chris Meffert
Born in Ocala, Florida, Meffert graduated from Ocala High School. He then received his bachelor's degree from Florida State University and his law degree from
the Florida State University College of Law. He served as an assistant attorney general of Florida and then practiced law. In 1977, Meffert served as Mayor of
Ocala, Florida and was a Democrat. From 1980 to 1988, he served in the Florida House of Representatives. Meffert worked as a lobbyist and then was appointed
executive director of the Florida State Boxing Commission. Meffert died in Salt Springs, Florida in 2014. He had recently been diagnosed with amyotrophic
lateral sclerosis (ALS).
</item 10>
=== END ITEM id=3c67d5c8e04b4b3d ===

=== ITEM id=1a51cc8a78cfc374 ===
Gold sentences and facts:
Sentence 0: Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎ Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea. It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally unrecognized.[note 1]
  Fact 0.0: Israel, officially the State of Israel, is a sovereign state in Western Asia.
  Fact 0.1: Israel's Hebrew name is יִשְׂרָאֵל (Yisrā'el) and its Arabic name is إِسْرَائِيل (Isrāʼīl).
  Fact 0.2: The official Hebrew name of Israel is מְדִינַת יִשְׂרָאֵל (Medīnat Yisrā'el).
  Fact 0.3: The official Arabic name of Israel is دولة إِسْرَائِيل (Dawlat Isrāʼīl).
  Fact 0.4: Israel is situated in the Middle East.
  Fact 0.5: Israel is situated at the southeastern shore of the Mediterranean Sea.
  Fact 0.6: Israel is situated at the northern shore of the Gulf of Aqaba in the Red Sea.
  Fact 0.7: Israel shares land borders with Lebanon to the north.
  Fact 0.8: Israel shares land borders with Syria to the northeast.
  Fact 0.9: Israel shares land borders with Jordan to the east.
  Fact 0.10: Israel shares land borders with the Palestinian territories to the east and west.
  Fact 0.11: The Palestinian territories comprise the West Bank and the Gaza Strip.
  Fact 0.12: The Palestinian territories are claimed by the State of Palestine.
  Fact 0.13: The Palestinian territories are partially controlled by Israel.
  Fact 0.14: Israel shares a land border with Egypt to the southwest.
  Fact 0.15: Israel contains geographically diverse features within its relatively small area.
  Fact 0.16: Israel's financial and technology center is Tel Aviv.
  Fact 0.17: Jerusalem is Israel's self-designated capital.
  Fact 0.18: Jerusalem is the most populous individual city under the country's governmental administration.
  Fact 0.19: Israeli sovereignty over Jerusalem is internationally unrecognized.
Sentence 1: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 1.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 1.1: The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia.
  Fact 1.2: From the mid-18th century, the Al Saud, imbued with the religious zeal of the Wahhabi Islamic movement, became aggressively expansionist.
  Fact 1.3: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 1.4: Between 1902 and 1927, the Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 1.5: Those wars resulted in Abdulaziz establishing the Kingdom of Saudi Arabia in 1930.
Sentence 2: In 1963 Flexer moved to Canada settling in Winnipeg, Manitoba where he became involved in the anti-war movement protesting the Vietnam War and participated in the celebrated removal of Dow Chemical from the U of M campus. In 1968 he moved to Montreal. Following a brief stay in Israel in 1970, where he lived and worked on kibbutz Gan-Shmuel, he moved back to Canada and settled in Toronto in 1970. There he joined the Waffle, a radical socialist tendency within the New Democratic Party, becoming its provincial organizer in Ontario. Moving leftward, he helped form the Red Circle, a Marxist tendency within the Waffle. When the Waffle was forced out of the NDP in 1972, Flexer and the Red Circle split with the Waffle, opposing its decision to leave the NDP, and tried to continue Marxist activities within the NDP.
  Fact 2.0: In 1963 Flexer moved to Canada, settling in Winnipeg, Manitoba.
  Fact 2.1: Flexer became involved in the anti-war movement protesting the Vietnam War in Winnipeg.
  Fact 2.2: Flexer participated in the celebrated removal of Dow Chemical from the U of M campus.
  Fact 2.3: In 1968 Flexer moved to Montreal.
  Fact 2.4: Following a brief stay in Israel in 1970, Flexer lived and worked on kibbutz Gan-Shmuel.
  Fact 2.5: Flexer moved back to Canada in 1970 and settled in Toronto.
  Fact 2.6: In Toronto, Flexer joined the Waffle, a radical socialist tendency within the New Democratic Party.
  Fact 2.7: Flexer became the Waffle's provincial organizer in Ontario.
  Fact 2.8: Flexer helped form the Red Circle, a Marxist tendency within the Waffle.
  Fact 2.9: When the Waffle was forced out of the NDP in 1972, Flexer and the Red Circle split with the Waffle.
  Fact 2.10: Flexer and the Red Circle opposed the Waffle's decision to leave the NDP.
  Fact 2.11: Flexer and the Red Circle tried to continue Marxist activities within the NDP.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea, north of Yemen.
  Fact 3.3: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal.
  Fact 3.4: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 3.5: Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.6: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.7: Because the boundaries are undefined, the exact size of Saudi Arabia remains unknown.
  Fact 3.8: The Saudi government estimate of the country's size is 2,217,949 square kilometres.
  Fact 3.9: Other reputable estimates of the country's size vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 3.10: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 3.11: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas.
  Fact 3.12: In the early 1990s, population distribution varied greatly among the densely populated interior oases.
  Fact 3.13: In the early 1990s, population distribution varied greatly among the vast, almost empty deserts.

Retrieved items:
<item 1>
Zubarah
Zubarah (), also referred to as Al Zubarah or Az Zubarah, is a ruined and ancient fort located on the north western coast of the Qatar peninsula in the Al
Shamal municipality, about 105 km from the Qatari capital of Doha. It was founded by Shaikh Muhammed bin Khalifa, the founder father of Al Khalifa royal family
of Bahrain, the main and principal Utub tribe in the first half of the eighteenth century. It was designated a UNESCO World Heritage Site in 2013.
</item 1>

<item 2>
Umayyad Caliphate
From the caliphate's north-western African bases, a series of raids on coastal areas of the Visigothic Kingdom paved the way to the permanent occupation of most
of Iberia by the Umayyads (starting in 711), and on into south-eastern Gaul (last stronghold at Narbonne in 759). Hisham's reign witnessed the end of expansion
in the west, following the defeat of the Arab army by the Franks at the Battle of Tours in 732. In 739 a major Berber Revolt broke out in North Africa, which
was subdued only with difficulty, but it was followed by the collapse of Umayyad authority in al-Andalus. In India the Arab armies were defeated by the south
Indian Chalukya dynasty and by the north Indian Pratiharas Dynasty in the 8th century and the Arabs were driven out of India. In the Caucasus, the confrontation
with the Khazars peaked under Hisham: the Arabs established Derbent as a major military base and launched several invasions of the northern Caucasus, but failed
to subdue the nomadic Khazars.
</item 2>

<item 3>
Banu Amela
They trace their genealogy back to Amela bin Saba'a bin Yashjeb bin Ya'arib bin Qahtan who left Yemen after the fourth destruction of the Marib Dam around 200
B.C. They dwelled in Jordan and Syria settling the southern highlands and eastern valley of modern Lebanon.
</item 3>

<item 4>
Ashur-nirari V
Ashur-nirari V was a son of Adad-nirari III, and preceded by his brother, Ashur-dan III. He inherited a difficult situation from his predecessor. The Assyrian
rulership was severely limited by the influence of court dignitaries, particularly that of Shamshi-ilu, who was the commander-in-chief (turtanu). According to
the eponym canon, for four years the king was compelled to stay "in the land." It was customary for the Assyrian king to campaign every year, and such an
indication usually meant the kingship had been seriously weakened. In his fourth and fifth regnal years, however, he campaigned to Namri (Namar). In 746 BC, a
revolt broke out again, and in the following year the throne was seized by Tiglath-Pileser III, who may have been his brother or his son, or, alternatively, a
usurper with no relationship to the previous royal house at all.
</item 4>

<item 5>
Murrah River
Formed by the confluence of the Mumbulla Creek and Dry River, approximately southeast by south of Quaama, the Murrah River flows generally east, before flowing
into Murrah Lagoon and reaching its mouth into the Tasman Sea of the South Pacific Ocean north of Murrah Beach. The length of the course of the river varies
between and .
</item 5>

<item 6>
Umayyad Caliphate
Around 746, Abu Muslim assumed leadership of the Hashimiyya in Khurasan. In 747, he successfully initiated an open revolt against Umayyad rule, which was
carried out under the sign of the black flag. He soon established control of Khurasan, expelling its Umayyad governor, Nasr ibn Sayyar, and dispatched an army
westwards. Kufa fell to the Hashimiyya in 749, the last Umayyad stronghold in Iraq, Wasit, was placed under siege, and in November of the same year Abu al-Abbas
was recognized as the new caliph in the mosque at Kufa.[citation needed] At this point Marwan mobilized his troops from Harran and advanced toward Iraq. In
January 750 the two forces met in the Battle of the Zab, and the Umayyads were defeated. Damascus fell to the Abbasids in April, and in August, Marwan was
killed in Egypt.
</item 6>

<item 7>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 7>

<item 8>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 8>

<item 9>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 9>

<item 10>
Iran
Comprising a land area of 1,648,195 km2 (636,372 sq mi), it is the second-largest country in the Middle East and the 18th-largest in the world. With 78.4
million inhabitants, Iran is the world's 17th-most-populous country. It is the only country that has both a Caspian Sea and an Indian Ocean coastline. Iran has
long been of geostrategic importance because of its central location in Eurasia and Western Asia, and its proximity to the Strait of Hormuz.
</item 10>

<item 11>
Xorazm Region
Xorazm Region (Uzbek: Xorazm viloyati, Хоразм вилояти, خارەزم ۋىلايەتى) or Khorezm Region as it is still more commonly known, is a viloyat (region) of
Uzbekistan located in the northwest of the country in the lower reaches of the Amu-Darya River. It borders with Turkmenistan, Karakalpakstan, and Bukhara
Region. It covers an area of 6,464 square kilometres (2,496 sq mi). The population is estimated to be around 1,776,700, with some 80% living in rural areas.
</item 11>

<item 12>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 12>

<item 13>
Lake Urana Nature Reserve
The Lake Urana Nature Reserve is a protected nature reserve situated adjacent to Lake Urana, a salt lake, that is located in the Riverina region of New South
Wales in eastern Australia. The reserve is situated near the rural locality of . The lake is shallow and intermittently filled by flooding that forms in a
natural depression. The lake fills every 10 to 20 years and retains water for several years; with no natural outflow, it is drained via evaporation.
</item 13>

<item 14>
The World (archipelago)
The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a
world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from
Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was
originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist
companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
</item 14>

<item 15>
Punjab, Pakistan
The Punjabis followed a diverse plethora of faiths, mainly comprising Hinduism[citation needed] , when the Muslim Umayyad army led by Muhammad bin Qasim
conquered Sindh and Southern Punjab in 712, by defeating Raja Dahir. The Umayyad Caliphate was the second Islamic caliphate established after the death of
Muhammad. It was ruled by the Umayyad dynasty, whose name derives from Umayya ibn Abd Shams, the great-grandfather of the first Umayyad caliph. Although the
Umayyad family originally came from the city of Mecca, their capital was Damascus. Muhammad bin Qasim was the first to bring message of Islam to the population
of Punjab.[citation needed] Punjab was part of different Muslim Empires consisting of Afghans and Turkic peoples in co-operation with local Punjabi tribes and
others.[citation needed] In the 11th century, during the reign of Mahmud of Ghazni, the province became an important centre with Lahore as its second
capital[citation needed] of the Ghaznavid Empire based out of Afghanistan.
</item 15>

<item 16>
Deuteronilus Mensae
Deuteronilus Mensae is a region on Mars 937 km across and centered at . It covers 344°–325° West and 40°–48° North. Deuteronilus region lies just to the north
of Arabia Terra and is included in the Ismenius Lacus quadrangle. It is along the dichotomy boundary, that is between the old, heavily cratered southern
highlands and the low plains of the northern hemisphere. The region contains flat-topped knobby terrain that may have been formed by glaciers at some time in
the past. Deuteronilus Mensae is to the immediate west of Protonilus Mensae and Ismeniae Fossae. Glaciers persist in the region in modern times, with at least
one glacier estimated to have formed as recently as 100,000 to 10,000 years ago. Recent evidence from the radar on the Mars Reconnaissance Orbiter has shown
that parts of Deuteronilus Mensae do indeed contain ice.
</item 16>

<item 17>
Shiraz
Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of
Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from
Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed
through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing
trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus
fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has
a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
</item 17>

<item 18>
Census of Quirinius
The Census of Quirinius was a census of Judea taken by Publius Sulpicius Quirinius, Roman governor of Syria, upon the imposition of direct Roman rule in 6 CE.
The Gospel of Luke uses it as the narrative means to establish the birth of Jesus (), but places it within the reign of Herod the Great, who died 9 years
earlier. No satisfactory explanation of the contradiction seems possible, and most scholars think that the author of the gospel made an error.
</item 18>

<item 19>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 19>

<item 20>
Shire of Mirani
The Shire of Mirani was a local government area located in the North Queensland region of Queensland, Australia. The shire, administered from the town of
Mirani, covered an area of , and existed as a local government entity from 1916 until 2008, when it amalgamated with the City of Mackay and the Shire of Sarina
to form the Mackay Region.
</item 20>

<item 21>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 21>

<item 22>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf of Mexico basin is roughly oval and is approximately 810
nautical miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida
Straits between the U.S. and Cuba, and with the Caribbean Sea (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and
Cuba. With the narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km
(615,000 sq mi). Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion
Imperial gallons, 660 quadrillion US gallons, 2.5 million km or 600,000 cu mi). The Gulf of Mexico is one of the most important offshore petroleum production
regions in the world, comprising one - sixth of the United States' total production.
</item 22>

<item 23>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf's basin is roughly oval and is approximately 810 nautical
miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida Straits
between the U.S. and Cuba, and with the Caribbean (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and Cuba. With the
narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km (615,000 sq mi).
Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion Imperial gallons,
660 quadrillion US gallons, 2.5 million km or 600,000 cu mi).
</item 23>

<item 24>
Ur
Ur (Sumerian: Urim; Sumerian Cuneiform: 𒋀𒀕𒆠 URIM or 𒋀𒀊𒆠 URIM; Akkadian: Uru; Arabic: أور ‎ ‎) was an important Sumerian city - state in ancient Mesopotamia,
located at the site of modern Tell el - Muqayyar (Arabic: تل المقير ‎ ‎) in south Iraq's Dhi Qar Governorate. Although Ur was once a coastal city near the mouth
of the Euphrates on the Persian Gulf, the coastline has shifted and the city is now well inland, on the south bank of the Euphrates, 16 kilometres (9.9 mi) from
Nasiriyah in modern - day Iraq.
</item 24>

<item 25>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 25>

<item 26>
Partition of the Ottoman Empire
On the Arabian Peninsula, the Arabs were able to establish a number of independent states. In 1916 Hussein bin Ali, Sharif of Mecca, established the Kingdom of
Hejaz, while the Emirate of Riyadh was transformed into the Sultanate of Nejd. In 1926 the Kingdom of Nejd and Hejaz was formed, which in 1932 became the
kingdom of Saudi Arabia. The Mutawakkilite Kingdom of Yemen became independent in 1918, while the Arab States of the Persian Gulf became de facto British
protectorates, with some internal autonomy.
</item 26>

<item 27>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 27>

<item 28>
Iran
Iran has an area of 1,648,195 km2 (636,372 sq mi). Iran lies between latitudes 24° and 40° N, and longitudes 44° and 64° E. Its borders are with Azerbaijan (611
km or 380 mi, with Azerbaijan-Naxcivan exclave, 179 km or 111 mi) and Armenia (35 km or 22 mi) to the north-west; the Caspian Sea to the north; Turkmenistan
(992 km or 616 mi) to the north-east; Pakistan (909 km or 565 mi) and Afghanistan (936 km or 582 mi) to the east; Turkey (499 km or 310 mi) and Iraq (1,458 km
or 906 mi) to the west; and finally the waters of the Persian Gulf and the Gulf of Oman to the south.
</item 28>

<item 29>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 29>

<item 30>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 30>

<item 31>
District of Ungava
The District of Ungava was a regional administrative district of Canada's Northwest Territories from 1895 to 1920, although it effectively ceased operation in
1912. It covered the northern portion of what is today Quebec, the interior of Labrador, and the offshore islands to the west and north of Quebec, which are now
part of Nunavut.
</item 31>

<item 32>
Shamal (wind)
A shamal (, 'north') is a northwesterly wind blowing over Iraq and the Persian Gulf states (including Saudi Arabia and Kuwait), often strong during the day, but
decreasing at night. This weather effect occurs anywhere from once to several times a year, mostly in summer but sometimes in winter. The resulting wind
typically creates large sandstorms that impact Iraq, most sand having been picked up from Jordan and Syria.
</item 32>

<item 33>
Geology
Some modern scholars, such as Fielding H. Garrison, are of the opinion that the origin of the science of geology can be traced to Persia after the Muslim
conquests had come to an end. Abu al-Rayhan al-Biruni (973–1048 CE) was one of the earliest Persian geologists, whose works included the earliest writings on
the geology of India, hypothesizing that the Indian subcontinent was once a sea. Drawing from Greek and Indian scientific literature that were not destroyed by
the Muslim conquests, the Persian scholar Ibn Sina (Avicenna, 981–1037) proposed detailed explanations for the formation of mountains, the origin of
earthquakes, and other topics central to modern geology, which provided an essential foundation for the later development of the science. In China, the polymath
Shen Kuo (1031–1095) formulated a hypothesis for the process of land formation: based on his observation of fossil animal shells in a geological stratum in a
mountain hundreds of miles from the ocean, he inferred that the land was formed by erosion of the mountains and by deposition of silt.
</item 33>

<item 34>
Kievan Rus'
Prior to the emergence of Kievan Rus' in the 9th century AD, the lands between the Baltic Sea and Black Sea were primarily populated by eastern Slavic tribes.
In the northern region around Novgorod were the Ilmen Slavs and neighboring Krivichi, who occupied territories surrounding the headwaters of the West Dvina,
Dnieper, and Volga Rivers. To their north, in the Ladoga and Karelia regions, were the Finnic Chud tribe. In the south, in the area around Kiev, were the
Poliane, a group of Slavicized tribes with Iranian origins, the Drevliane to the west of the Dnieper, and the Severiane to the east. To their north and east
were the Vyatichi, and to their south was forested land settled by Slav farmers, giving way to steppelands populated by nomadic herdsmen.
</item 34>

<item 35>
Munmurra River
Munmurra River, a perennial river of the Hunter River catchment, is located in the Upper Hunter region of New South Wales, Australia.
</item 35>

<item 36>
Gulf of Mexico
The Gulf of Mexico (Spanish: Golfo de México) is an ocean basin and a marginal sea of the Atlantic Ocean,  largely surrounded by the North American continent.
It is bounded on the northeast, north and northwest by the Gulf Coast of the United States, on the southwest and south by Mexico, and on the southeast by Cuba.
The U.S. states of Texas, Louisiana, Mississippi, Alabama, and Florida border the Gulf on the north, which are often referred to as the "Third Coast", in
comparison with the U.S. Atlantic and Pacific coasts.
</item 36>

<item 37>
Iraq War
The Iraq War was a protracted armed conflict that began in 2003 with the invasion of Iraq by a United States - led coalition that overthrew the government of
Saddam Hussein. The conflict continued for much of the next decade as an insurgency emerged to oppose the occupying forces and the post-invasion Iraqi
government. An estimated 151,000 to 600,000 or more Iraqis were killed in the first 3 -- 4 years of conflict. The U.S. became re-involved in 2014 at the head of
a new coalition; the insurgency and many dimensions of the civil armed conflict continue. The invasion occurred as part of a declared war against international
terrorism and its sponsors under the administration of U.S. President George W. Bush following the September 11 terrorist attacks.
</item 37>

<item 38>
Iran
Iran (/aɪˈræn/ or i/ɪˈrɑːn/; Persian: Irān – ایران‎‎ [ʔiːˈɾɒːn] ( listen)), also known as Persia (/ˈpɜːrʒə/ or /ˈpɜːrʃə/), officially the Islamic Republic of
Iran (جمهوری اسلامی ایران – Jomhuri ye Eslāmi ye Irān [d͡ʒomhuːˌɾije eslɒːˌmije ʔiːˈɾɒːn]), is a sovereign state in Western Asia. It is bordered to the
northwest by Armenia, the de facto Nagorno-Karabakh Republic, and Azerbaijan; to the north by Kazakhstan and Russia across the Caspian Sea; to the northeast by
Turkmenistan; to the east by Afghanistan and Pakistan; to the south by the Persian Gulf and the Gulf of Oman; and to the west by Turkey and Iraq.
</item 38>

<item 39>
Umayyad Caliphate
Most historians[who?] consider Caliph Muawiyah (661–80) to have been the second ruler of the Umayyad dynasty, even though he was the first to assert the
Umayyads' right to rule on a dynastic principle. It was really the caliphate of Uthman Ibn Affan (644–656), a member of Umayyad clan himself, that witnessed the
revival and then the ascendancy of the Umayyad clan to the corridors of power. Uthman placed some of the trusted members of his clan at prominent and strong
positions throughout the state. Most notable was the appointment of Marwan ibn al-Hakam, Uthman's first cousin, as his top advisor, which created a stir among
the Hashimite companions of Muhammad, as Marwan along with his father Al-Hakam ibn Abi al-'As had been permanently exiled from Medina by Muhammad during his
lifetime. Uthman also appointed as governor of Kufa his half-brother, Walid ibn Uqba, who was accused by Hashmites of leading prayer while under the influence
of alcohol.
</item 39>

<item 40>
Military history of the United States
The Persian Gulf War was a conflict between Iraq and a coalition force of 34 nations led by the United States. The lead up to the war began with the Iraqi
invasion of Kuwait in August 1990 which was met with immediate economic sanctions by the United Nations against Iraq. The coalition commenced hostilities in
January 1991, resulting in a decisive victory for the U.S. led coalition forces, which drove Iraqi forces out of Kuwait with minimal coalition deaths. Despite
the low death toll, over 180,000 US veterans would later be classified as "permanently disabled" according to the US Department of Veterans Affairs (see Gulf
War Syndrome). The main battles were aerial and ground combat within Iraq, Kuwait and bordering areas of Saudi Arabia. Land combat did not expand outside of the
immediate Iraq/Kuwait/Saudi border region, although the coalition bombed cities and strategic targets across Iraq, and Iraq fired missiles on Israeli and Saudi
cities.
</item 40>

<item 41>
Armenia
During the late 6th century BC, the first geographical entity that was called Armenia by neighboring populations was established under the Orontid Dynasty
within the Achaemenid Empire, as part of the latters' territories. The kingdom became fully sovereign from the sphere of influence of the Seleucid Empire in 190
BC under King Artaxias I and begun the rule of the Artaxiad dynasty. Armenia reached its height between 95 and 66 BC under Tigranes the Great, becoming the most
powerful kingdom of its time east of the Roman Republic.
</item 41>

<item 42>
Siege of Jerusalem (636–637)
In 634, Abu Bakr died and was succeeded by Umar, who continued his own war of conquest. In May 636, Emperor Heraclius launched a major expedition to regain the
lost territory, but his army was defeated decisively at the Battle of Yarmouk in August 636. Thereafter, Abu Ubaidah, the Muslim commander - in - chief of the
Rashidun army in Syria, held a council of war in early October 636 to discuss future plans. Opinions of objectives varied between the coastal city of Caesarea
and Jerusalem. Abu Ubaidah could see the importance of both these cities, which had resisted all Muslim attempts at capture. Unable to decide on the matter, he
wrote to Caliph Umar for instructions. In his reply, the caliph ordered them to capture the latter. Accordingly, Abu Ubaidah marched towards Jerusalem from
Jabiya, with Khalid ibn Walid and his mobile guard leading the advance. The Muslims arrived at Jerusalem around early November, and the Byzantine garrison
withdrew into the fortified city.
</item 42>

<item 43>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 43>

<item 44>
Gulf War
The Gulf War (2 August 1990 -- 28 February 1991), codenamed Operation Desert Shield (2 August 1990 -- 17 January 1991) for operations leading to the buildup of
troops and defence of Saudi Arabia and Operation Desert Storm (17 January 1991 -- 28 February 1991) in its combat phase, was a war waged by coalition forces
from 35 nations led by the United States against Iraq in response to Iraq's invasion and annexation of Kuwait.
</item 44>

<item 45>
Icaria Planum
Icaria Planum is a region on Mars in the Thaumasia quadrangle of Mars that is 566.59 km across and is located at 43.27 S and
</item 45>

<item 46>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 46>

<item 47>
Kharg, Iran
Kharg (; also Romanized as Khārk) is a city in and capital of Kharg District, in Bushehr County, Bushehr Province, Iran. At the 2006 census, its population was
8,196, in 1,963 families. Kharg is located on Kharg Island in the Persian Gulf.
</item 47>

<item 48>
Geography of Saudi Arabia
The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen.
Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The
kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly
two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size
of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and
2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the
towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
</item 48>

<item 49>
Portugal
After defeating the Visigoths in only a few months, the Umayyad Caliphate started expanding rapidly in the peninsula. Beginning in 711, the land that is now
Portugal became part of the vast Umayyad Caliphate's empire of Damascus, which stretched from the Indus river in the Indian sub-continent (now Pakistan) up to
the South of France, until its collapse in 750. That year the west of the empire gained its independence under Abd-ar-Rahman I with the establishment of the
Emirate of Córdoba. After almost two centuries, the Emirate became the Caliphate of Córdoba in 929, until its dissolution a century later in 1031 into no less
than 23 small kingdoms, called Taifa kingdoms.
</item 49>

<item 50>
Operation Praying Mantis
According to Bradley Peniston, the attack by the U.S. helped pressure Iran to agree to a ceasefire with Iraq later that summer, ending the eight-year conflict
between the Persian Gulf neighbors.
</item 50>
=== END ITEM id=1a51cc8a78cfc374 ===

=== ITEM id=b868ce09d40dbdc0 ===
Gold sentences and facts:
Sentence 0: WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated Shirley in the Town of Glenmore in southeastern Brown County.
  Fact 0.0: WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin.
  Fact 0.1: WAPL serves the Green Bay and Appleton-Oshkosh areas.
  Fact 0.2: WAPL is owned by Woodward Communications.
  Fact 0.3: WAPL has studios on College Avenue in Appleton.
  Fact 0.4: WAPL's transmitting facilities are located near the WGBA Tower west of unincorporated Shirley in the Town of Glenmore.
  Fact 0.5: WAPL's transmitting facilities are in southeastern Brown County.
Sentence 1: John C. Petersen (November 2, 1842 – July 10, 1887) was an American butcher and farmer from Appleton, Wisconsin who served as a member of the Wisconsin State Assembly from Outagamie County. He was elected in 1878 as a Greenbacker, and was re-elected the next year as a "Greenback Democrat" (even though he was opposed by a Democrat).
  Fact 1.0: John C. Petersen was born on November 2, 1842 and died on July 10, 1887.
  Fact 1.1: John C. Petersen was an American butcher and farmer from Appleton, Wisconsin.
  Fact 1.2: John C. Petersen served as a member of the Wisconsin State Assembly from Outagamie County.
  Fact 1.3: John C. Petersen was elected in 1878 as a Greenbacker.
  Fact 1.4: John C. Petersen was re-elected the next year as a 'Greenback Democrat'.
  Fact 1.5: John C. Petersen was opposed by a Democrat in his re-election.
Sentence 2: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin (school district also serves parts of Shawano, Outagamie and Oconto counties), that serves students in grades 9 through 12. Its mascot is the Red Raider.
  Fact 2.0: Pulaski High School is a public high school in Pulaski, Wisconsin, in Brown County, Wisconsin.
  Fact 2.1: The school district of Pulaski High School also serves parts of Shawano, Outagamie and Oconto counties.
  Fact 2.2: Pulaski High School serves students in grades 9 through 12.
  Fact 2.3: The mascot of Pulaski High School is the Red Raider.
Sentence 3: Born in Green Bay, Wisconsin, Quinn was a realtor and served on the Green Bay Common Council, the Brown County, Wisconsin Board of Supervisors, the local Board of Education, and the Wisconsin State Assembly from 1955 until 1973. He was a Republican.
  Fact 3.0: Quinn was born in Green Bay, Wisconsin.
  Fact 3.1: Quinn was a realtor.
  Fact 3.2: Quinn served on the Green Bay Common Council.
  Fact 3.3: Quinn served on the Brown County, Wisconsin Board of Supervisors.
  Fact 3.4: Quinn served on the local Board of Education.
  Fact 3.5: Quinn served in the Wisconsin State Assembly from 1955 until 1973.
  Fact 3.6: Quinn was a Republican.

Retrieved items:
<item 1>
WNFL
WNFL (1440 AM) is an American all-sports radio station located in Green Bay, Wisconsin. The station is locally owned and operated by Midwest Communications,
which owns six other stations in Northeast Wisconsin. WNFL is an affiliate of Fox Sports Radio, carrying much of their line-up. It airs one minute news updates
from CBS at approximately 45 minutes past the hour. In addition to the station's sports-talk offerings, WNFL airs Milwaukee Bucks basketball play-by-play and
local high school football and basketball games. Milwaukee Brewers baseball games during the work week are also on WNFL, with night and weekend games on sister
station WTAQ.
</item 1>

<item 2>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 2>

<item 3>
WCTW
WCTW ("98.5 The Cat") is a hot adult contemporary music formatted radio station licensed to Catskill, New York, and serving Columbia and Greene counties as well
as the upper Hudson Valley, the southern Capital District, and Berkshire County, Massachusetts. The station is owned by iHeartMedia and broadcasts at 4.7 kW ERP
from the center tower of the three-tower array used by former sister station WCKL, on Route 9-G in Greenport, New York. WCTW's signal can be received as far
north as Albany and as far south as Poughkeepsie; however, the station begins to mix with co-channel WCKM-FM and WTRY-FM (on 98.3) north of Albany.
</item 3>

<item 4>
WNAM
WNAM (1280 AM) is an adult standards formatted radio station licensed to Neenah-Menasha, Wisconsin, that serves the Appleton-Oshkosh area. The station is owned
by Cumulus Media. It uses the "America's Best Music" format supplied by co-owned Westwood One, that combines soft oldies and soft adult contemporary music with
a few standards songs each hour.
</item 4>

<item 5>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 5>

<item 6>
WRLS-FM
WRLS-FM (92.3 FM) is a radio station licensed to serve the community of Hayward, Wisconsin, United States. The station's broadcast license is held by
Vacationland Broadcasting, Inc.
</item 6>

<item 7>
WAPL
WAPL (105.7 FM) is a classic rock formatted radio station licensed to Appleton, Wisconsin, that serves the Green Bay and Appleton-Oshkosh areas. The station is
owned by Woodward Communications, and has studios on College Avenue in Appleton, with transmitting facilities located near the WGBA Tower west of unincorporated
Shirley in the Town of Glenmore in southeastern Brown County.
</item 7>

<item 8>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 8>

<item 9>
WIZE
WIZE (1340 AM) — branded WIZE AM 1340 — is a commercial radio station in Springfield, Ohio owned by iHeartMedia, Inc. as part of their Dayton cluster. The
station's main format is classic country targeted towards Springfield, and their transmitter - and former studios - are also located in Springfield.
</item 9>

<item 10>
WRMN
WRMN (1410 AM) is an American radio station licensed to serve the community of Elgin, Illinois. The station's broadcast license is held by Elgin Community
Broadcasting LLC.
</item 10>
=== END ITEM id=b868ce09d40dbdc0 ===
