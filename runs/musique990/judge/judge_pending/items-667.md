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

=== ITEM id=de90fb20c7f37238 ===
Gold sentences and facts:
Sentence 0: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 0.0: Israel is officially the State of Israel.
  Fact 0.1: Israel is a country in the Middle East.
  Fact 0.2: Israel lies on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea.
  Fact 0.3: Israel has a land border with Lebanon to the north.
  Fact 0.4: Israel has a land border with Syria to the northeast.
  Fact 0.5: Israel has a land border with Jordan on the east.
  Fact 0.6: Israel borders the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 0.7: Israel has a land border with Egypt to the southwest.
  Fact 0.8: Israel contains geographically diverse features within its relatively small area.
  Fact 0.9: Israel's economy and technology center is Tel Aviv.
  Fact 0.10: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 0.11: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 0.12: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 0.13: In 2017, 74.7% of Israel's population was Jewish.
  Fact 0.14: In 2017, 20.8% of Israel's population was Arab.
  Fact 0.15: In 2017, 4.5% of Israel's population was of other groups.
Sentence 1: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 1.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 1.1: Saudi Arabia is the largest country of Arabia.
  Fact 1.2: Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 1.3: Saudi Arabia lies north of Yemen.
  Fact 1.4: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal.
  Fact 1.5: Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 1.6: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 1.7: Because Saudi Arabia's boundaries are undefined, the exact size of the country remains unknown.
  Fact 1.8: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic or North Yemen, and the People's Democratic Republic of Yemen or South Yemen.
  Fact 1.9: The Saudi government estimates the country at 2,217,949 square kilometres.
  Fact 1.10: Other reputable estimates of Saudi Arabia's area vary between 2,149,690 and 2,240,000 square kilometres.
  Fact 1.11: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 1.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 2: Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
  Fact 2.0: Shiraz is the economic center of southern Iran.
  Fact 2.1: The second half of the 19th century witnessed economic developments that greatly changed the economy of Shiraz.
  Fact 2.2: The opening of the Suez Canal in 1869 allowed extensive import into southern Iran of inexpensive European factory-made goods.
  Fact 2.3: The European factory-made goods were imported into southern Iran either directly from Europe or via India.
  Fact 2.4: Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton.
  Fact 2.5: Many of these export crops passed through Shiraz on their way to the Persian Gulf.
  Fact 2.6: Iranian long-distance merchants from Fars developed marketing networks for these commodities.
  Fact 2.7: Iranian merchants from Fars established trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.
  Fact 2.8: Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice.
  Fact 2.9: Industries in Shiraz such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate.
  Fact 2.10: Shiraz has a major oil refinery.
  Fact 2.11: Shiraz is a major center for Iran's electronic industries.
  Fact 2.12: 53% of Iran's electronic investment has been centered in Shiraz.

Retrieved items:
<item 1>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 1>

<item 2>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 2>

<item 3>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 3>

<item 4>
Israel
Israel is served by two international airports, Ben Gurion International Airport, the country's main hub for international air travel near Tel Aviv-Yafo, Ovda
Airport in the south, as well as several small domestic airports. Ben Gurion, Israel's largest airport, handled over 12.1 million passengers in 2010. On the
Mediterranean coast, Haifa Port is the country's oldest and largest port, while Ashdod Port is one of the few deep water ports in the world built on the open
sea. In addition to these, the smaller Port of Eilat is situated on the Red Sea, and is used mainly for trading with Far East countries.
</item 4>

<item 5>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 5>

<item 6>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 6>

<item 7>
Route 888 (Israel)
Route 888 is a north-south regional highway in northern Israel. It begins at Beit Tzida junction with Highway 87 and ends at Beit HaMekhes junction with Highway
91.
</item 7>

<item 8>
Banana production in the United States
The first commercial banana farm in the United States was established in Florida, near Silver Lake, in 1876. A number of independent banana farms and cultivars
have been located in a number of areas, reaching as far north as the southern Midwest and Ohio river, where wild banana trees can be found along the banks of
the Ohio at far southern Illinois, Indiana, and Missouri, just north of Kentucky. This region equates roughly with the northernmost terminus of the subtropical
crop - growing region of the US, which ends at about Cincinnati, Ohio, and further east in cities and locations such as Philadelphia, Pennsylvania, New York
City and Long Island in New York, and coastal regions of southern New England. Banana growth further west along this ecological transition line, such as in
central to northern Missouri and northern Kansas / far southern Nebraska is highly dubious and uncertain, due to extreme temperature fluctuations and an
increase in aridity.
</item 8>

<item 9>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 9>

<item 10>
Geography of the United States
The United States shares land borders with Canada (to the north) and Mexico (to the south), and a territorial water border with Russia in the northwest, and two
territorial water borders in the southeast between Florida and Cuba, and Florida and the Bahamas. The contiguous forty-eight states are otherwise bounded by the
Pacific Ocean on the west, the Atlantic Ocean on the east, and the Gulf of Mexico to the southeast. Alaska borders the Pacific Ocean to the south, the Bering
Strait to the west, and the Arctic Ocean to the north, while Hawaii lies far to the southwest of the mainland in the Pacific Ocean.
</item 10>
=== END ITEM id=de90fb20c7f37238 ===

=== ITEM id=d089d99c21e6273d ===
Gold sentences and facts:
Sentence 0: Baskin-Robbins is an American chain of ice cream and cake specialty shop restaurants. Based in Canton, Massachusetts, it was founded in 1945 by Burt Baskin and Irv Robbins in Glendale, California. It claims to be the world's largest chain of ice cream specialty stores, with 7,500 locations, including nearly 2,500 shops in the United States and over 5,000 in other countries as of December 28, 2013. Baskin-Robbins sells ice cream in nearly 50 countries.
  Fact 0.0: Baskin-Robbins is an American chain of ice cream and cake specialty shop restaurants.
  Fact 0.1: Baskin-Robbins is based in Canton, Massachusetts.
  Fact 0.2: Baskin-Robbins was founded in 1945 by Burt Baskin and Irv Robbins in Glendale, California.
  Fact 0.3: Baskin-Robbins claims to be the world's largest chain of ice cream specialty stores.
  Fact 0.4: Baskin-Robbins had 7,500 locations as of December 28, 2013.
  Fact 0.5: Baskin-Robbins had nearly 2,500 shops in the United States as of December 28, 2013.
  Fact 0.6: Baskin-Robbins had over 5,000 shops in other countries as of December 28, 2013.
  Fact 0.7: Baskin-Robbins sells ice cream in nearly 50 countries.
Sentence 1: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American River! ''
  Fact 1.0: Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan.
  Fact 1.1: Brannan hurriedly set up a store to sell gold prospecting supplies.
  Fact 1.2: Brannan walked through the streets of San Francisco holding aloft a vial of gold.
  Fact 1.3: Brannan shouted "Gold! Gold! Gold from the American River!"
Sentence 2: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father, John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
  Fact 2.0: The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848.
  Fact 2.1: Sacramento was founded around an embarcadero.
  Fact 2.2: John Sutter, Sr. constructed the embarcadero a few years prior.
  Fact 2.3: The embarcadero was at the confluence of the American and Sacramento Rivers.
Sentence 3: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA. It has an enrollment of 2,035 students. It is part of the Twin Rivers Unified School District, and was formerly part of the Grant Unified School District.
  Fact 3.0: Rio Linda High School is a high school located in Rio Linda, Sacramento, CA.
  Fact 3.1: Rio Linda High School has an enrollment of 2,035 students.
  Fact 3.2: Rio Linda High School is part of the Twin Rivers Unified School District.
  Fact 3.3: Rio Linda High School was formerly part of the Grant Unified School District.

Retrieved items:
<item 1>
Ore Run
Ore Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson Township.
Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain Formation and the
Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, and the Oquaga association.
</item 1>

<item 2>
Howard Mill, California
Howard Mill (also, Howard Mill Station) is a former settlement in Lake County, California. It was located southwest of Three Crossing, at an elevation of 3514
feet (1071 m). Howard Mill still appeared on maps as of 1951.
</item 2>

<item 3>
West Mineral, Kansas
West Mineral is a city in Cherokee County, Kansas, United States. It is the home of Big Brutus, the second largest electric shovel in the world. As of the 2010
census, the city population was 185.
</item 3>

<item 4>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 4>

<item 5>
Baskin, Louisiana
Baskin is a village in Franklin Parish, Louisiana, United States. The population was 254 at the 2010 census, up from 188 in 2000. Baskin is located north of the
parish seat of Winnsboro.
</item 5>

<item 6>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 6>

<item 7>
Maxwell Land Grant
The Maxwell Land Grant, also known as the Beaubien-Miranda Land Grant, was a Mexican land grant in Colfax County, New Mexico and part of adjoining Las Animas
County, Colorado. This 1841 land grant was one of the largest contiguous private landholdings in the history of the United States. The New Mexico towns of
Cimarron, Colfax, Dawson, Elizabethtown, French, Lynn, Maxwell, Miami, Raton, Rayado, Springer, Ute Park and Vermejo Park, came to be located within the grant,
as well as numerous other towns that are now ghost towns.
</item 7>

<item 8>
Golden Nugget Atlantic City
Golden Nugget Atlantic City Location Atlantic City, New Jersey Address 1 Castle Boulevard Opening date June 19, 1985; 32 years ago (June 19, 1985) Theme Gold
Rush No. of rooms 728 Total gaming space 74,252 sq ft (6,898.2 m) Signature attractions Farley State Marina The Deck Notable restaurants Chart House Lillie's
Asian Cuisine Vic & Anthony's Casino type Land Owner Landry's, Inc. Previous names Trump's Castle Trump Marina Renovated in 1997, 2006, 2011 Website
www.goldennugget.com/atlantic city
</item 8>

<item 9>
Bering Sea
The Bering Sea is separated from the Gulf of Alaska by the Alaska Peninsula. It covers over and is bordered on the east and northeast by Alaska, on the west by
Russian Far East and the Kamchatka Peninsula, on the south by the Alaska Peninsula and the Aleutian Islands and on the far north by the Bering Strait, which
connects the Bering Sea to the Arctic Ocean's Chukchi Sea. Bristol Bay is the portion of the Bering Sea which separates the Alaska Peninsula from mainland
Alaska. The Bering Sea is named for Vitus Bering, a Danish navigator in Russian service, who in 1728 was the first European to systematically explore it,
sailing from the Pacific Ocean northward to the Arctic Ocean.
</item 9>

<item 10>
California Gold Rush
Rumors of the discovery of gold were confirmed in March 1848 by San Francisco newspaper publisher and merchant Samuel Brannan. Brannan hurriedly set up a store
to sell gold prospecting supplies, and walked through the streets of San Francisco, holding aloft a vial of gold, shouting ``Gold! Gold! Gold from the American
River! ''
</item 10>

<item 11>
Union Mill Complex
The Union Mill Complex, (also Bischoff's Chocolate Factory), is located at the junction of Milton Avenue (NY 50) and Prospect Street in Ballston Spa, New York,
United States. It is a complex of three late 19th-century brick buildings on a 4-acre (1.6 ha) lot, and the ruins of a dam.
</item 11>

<item 12>
Mount Bosworth
Mount Bosworth is located in the Canadian Rockies on the border of Alberta and British Columbia. The mountain is situated immediately northwest of Kicking Horse
Pass and straddles the shared border of Banff National Park with Yoho National Park. It was named in 1903 after George Morris Bosworth, an executive and
long-time employee of the Canadian Pacific Railway.
</item 12>

<item 13>
Bonogin, Queensland
Bonogin is a hinterland locality of City of Gold Coast in South East Queensland, Australia. According to the 2011 census it had a population of 4,182. It is on
the edge of the Gold Coast hinterland. It is about away from Brisbane.
</item 13>

<item 14>
Maitland, South Dakota
Maitland, originally called Garden City and sometimes misspelled Midland, is a ghost town in Lawrence County, South Dakota, United States. It was a mining
community that boomed during the Black Hills Gold Rush, but was abandoned by about 1915.
</item 14>

<item 15>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 15>

<item 16>
Woodchuck Lodge
Woodchuck Lodge, also known as John Burroughs Memorial State Historic Site is in Roxbury in the western Catskills of Delaware County, New York, was a summertime
home of naturalist John Burroughs. He is buried here, at the foot of a rock on which he played as a child. From the gravesite one has a panoramic view of
mountains.
</item 16>

<item 17>
Grease (film)
The opening beach scene was shot at Malibu's Leo Carrillo State Beach, making explicit reference to From Here to Eternity. The exterior Rydell scenes, including
the basketball, baseball and track segments, were shot at Venice High School in Venice, California, while the Rydell interiors, including the high school dance,
were filmed at Huntington Park High School. The sleepover was shot at a private house in East Hollywood. The Paramount Pictures studio lot was the location of
the scenes that involve Frosty Palace and the musical numbers ``Greased Lightning ''and`` Beauty School Dropout''. The drive - in movie scenes were shot at the
Burbank Pickwick Drive - In (it was closed and torn down in 1989 and a shopping center took its place). The race was filmed at the Los Angeles River, between
the First and Seventh Street Bridges, where many other films have been shot. The final scene where the carnival took place used John Marshall High School. And
due to budget cuts a short scene was filmed at Hazard Park in Los Angeles.
</item 17>

<item 18>
Bella Vista High School
Bella Vista High School is a public high school in Fair Oaks, California and a member of the San Juan Unified School District. In 2003, the California
Department of Education's School Recognition Program honored Bella Vista High School as a "California Distinguished School". It was also the only school in
Sacramento County to receive this honor in 2003. In 2009, it received the same recognition again from the California Department of Education. On November 18,
2010, the school celebrated its 50th anniversary with a special presentation for all past and current students. The presentation included a guided tour of the
school spotlighting where changes have been made throughout the campus since the school's foundation in 1960.
</item 18>

<item 19>
Coles Bashford
Coles Bashford (January 24, 1816 – April 25, 1878) was an American lawyer and politician who became the fifth Governor of Wisconsin, and one of the founders of
the U.S. Republican Party. His one term as governor ended in a bribery scandal that ended in him fleeing Wisconsin, but he was later instrumental in the
government of the newly formed Arizona Territory.
</item 19>

<item 20>
Spring Mountain District AVA
The Spring Mountain District AVA is an American Viticultural Area located in the Napa Valley AVA in California. Spring Mountain District AVA was officially
established as an American Viticulture Area in 1993. Encompassed within its bounds are about , of which about are planted to vineyards. Given the small crop
yields on hillsides, the region represents less than 2% of Napa Valley wine. Currently the region has just over 30 winegrowers.
</item 20>

<item 21>
Geography of the United States
The United States shares land borders with Canada (to the north) and Mexico (to the south), and a territorial water border with Russia in the northwest, and two
territorial water borders in the southeast between Florida and Cuba, and Florida and the Bahamas. The contiguous forty-eight states are otherwise bounded by the
Pacific Ocean on the west, the Atlantic Ocean on the east, and the Gulf of Mexico to the southeast. Alaska borders the Pacific Ocean to the south, the Bering
Strait to the west, and the Arctic Ocean to the north, while Hawaii lies far to the southwest of the mainland in the Pacific Ocean.
</item 21>

<item 22>
Mollhausen Mountains
The Mollhausen Mountains are found in the Mojave Desert of California in the United States. The small range is found south of Interstate 15 southwest of the
town of Baker. The mountains are located at the northwestern edge of the Devils Playground and south of the Soda Mountains.
</item 22>

<item 23>
Melbourne
The discovery of gold in Victoria in mid 1851 led to the Victorian gold rush, and Melbourne, which served as the major port and provided most services for the
region, experienced rapid growth. Within months, the city's population had increased by nearly three-quarters, from 25,000 to 40,000 inhabitants. Thereafter,
growth was exponential and by 1865, Melbourne had overtaken Sydney as Australia's most populous city. Additionally, Melbourne along with the Victorian regional
cities of Ballarat and Geelong became the wealthiest cities in the world during the Gold Rush era.
</item 23>

<item 24>
Salmita Mine
The Salmita Mine was a gold producer in the Northwest Territories, Canada during 1983 to 1987. The deposit was first discovered in 1945 and underground
exploration was carried out in 1951-1952. It was reactivated for exploration by Giant Yellowknife Mines Limited in 1975 and entered production in 1983. They
used the old camp and milling plant of the abandoned Tundra Mine, located a few kilometres to the south. The mine produced 179,906 troy ounces (5596 kg) of gold
from the milling of 238,177 tons of ore.
</item 24>

<item 25>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 25>

<item 26>
Black Hill, Victoria
Black Hill is a suburb of Ballarat, Victoria, Australia in the northeast of the city. It is named after the major landmark, Black Hill, on which there was
extensive and highly profitable open-cut gold mining from the early 1850s during the Victoria gold rush. The hill was originally given its indigenous name,
Bowdun, by surveyor William Urquhart.
</item 26>

<item 27>
Bakke Mountain
Bakke Mountain is a summit located in the town of Florida, Massachusetts. It was named for Master Sergeant Roald Bakke, who died in the collapse of Texas Tower
4. The mountain is the scene of wildlife and forest conservation efforts and serves as one of the primary sites of the Hoosac Wind Project. The Bakke Mountain
Wind Farm is a proposed alternative energy wind plant located on the mountain.
</item 27>

<item 28>
May Creek, British Columbia
May Creek is a creek located in the Boundary Country of British Columbia. The creek is a tributary of July Creek. May Creek flows into July Creek about five
miles west of Grand Forks, British Columbia. The creek has been mined for gold.
</item 28>

<item 29>
Jolly Jack's Lost Mine
Jolly Jack's Lost Mine is a legend about a hidden placer mine supposed to be located in the Boundary Country of British Columbia. The mine has been written
about by local historians and various magazines. Many have searched for the lost placer mine of Jolly Jack. It is a local legend in the Boundary Country.
</item 29>

<item 30>
Somes Bar, California
Somes Bar or Sommes Bar, is an unincorporated community in Siskiyou County, California, United States. Somes Bar is located on the Salmon River northwest of
Forks of Salmon. Somes Bar has a post office with ZIP code 95568, which opened in 1875. Somes Bar is named after George Somes, who found gold in the area in
1850. It was first located within Klamath County, California until it was absorbed by Siskiyou County when Klamath County was dissolved.
</item 30>

<item 31>
Mount Clarence King
Mount Clarence King, located in the Kings Canyon National Park, is named for Clarence King, who worked on the Whitney Survey, the first geological survey of
California. King later became the first chief of the United States Geological Survey.
</item 31>

<item 32>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 32>

<item 33>
Devil's Slide (California)
Devil's Slide is a coastal promontory in California, United States. It lies on the San Mateo County coast between Pacifica and Montara.
</item 33>

<item 34>
Ramsey Crossing, California
Ramsey Crossing is an unincorporated community in Placer County, California. Ramsey Crossing is located in Long Canyon, north of Devil Peak. It lies at an
elevation of 3681 feet (1122 m).
</item 34>

<item 35>
Broward Correctional Institution
The Broward Correctional Institution (BCI) was a correctional facility located in the former Country Estates CDP and in Southwest Ranches, Florida, operated by
the Florida Department of Corrections. The Region IV Correctional Facility Office is located on the grounds of Broward Correctional Institution in the former
Country Estates CDP. The prison was in proximity to Pembroke Pines. It was located along Sheridan Street, near U.S. Route 27.
</item 35>

<item 36>
Baskin-Robbins
Baskin-Robbins is an American chain of ice cream and cake specialty shop restaurants. Based in Canton, Massachusetts, it was founded in 1945 by Burt Baskin and
Irv Robbins in Glendale, California. It claims to be the world's largest chain of ice cream specialty stores, with 7,500 locations, including nearly 2,500 shops
in the United States and over 5,000 in other countries as of December 28, 2013. Baskin-Robbins sells ice cream in nearly 50 countries.
</item 36>

<item 37>
San Francisco Bay Area
The`` North Bay'' includes Marin, Sonoma, Napa, and Solano counties, and is the largest and least populated subregion. The western counties of Marin and Sonoma
are encased by the Pacific Ocean on the west and the bay on the east, and are characterized by its mountainous and woody terrain. Sonoma and Napa counties are
known internationally for their grape vineyards and wineries, and Solano county to the east, centered around Vallejo, is the fastest growing region in the Bay
Area.
</item 37>

<item 38>
Territorial evolution of the United States
Regarding internal borders, while territories could shift wildly in size, once established a state has commonly remained within its borders, barring small
changes due to river shifts. Only four states -- Maine, Kentucky, Vermont, and West Virginia -- have been created from land claimed by another state; all of the
others were created from territories or directly from acquisitions. The last state of the contiguous United States, commonly called the ``lower 48, ''was
admitted in 1912; the fiftieth and most recent state was admitted in 1959.
</item 38>

<item 39>
Hungry Jack's
Hungry Jack's Pty Ltd is the exclusive Australian master fast food franchise of Burger King Corporation. It is a wholly owned subsidiary of Competitive Foods
Australia, a privately held company owned by Jack Cowin. Hungry Jack's owns and operates or sub-licences all of the Burger King / Hungry Jack's restaurants in
Australia. As the master franchise for the country, the company is responsible for licensing new operators, opening its own stores and performing standards
oversight of franchised locations in that country. With over 390 locations across Australia, Hungry Jack's is the second largest franchise of Burger King in the
world (second to Carrols Corporation).
</item 39>

<item 40>
Aniak River
Aniak is a Yup'ik word meaning "the place where it comes out," which refers to the mouth of the Aniak River. This river played a role in the Placer Gold Rush of
1900–01, when prospectors from Nome rushed to the Kuskokwim River Delta after hearing of discoveries along the "Yellow River", later believed to be the Aniak
River because of the yellow tint from silt carried from headwater streams.
</item 40>

<item 41>
Mill City, Butte County, California
Mill City is a former settlement in Butte County, California, United States. It was located adjacent to and shared a post office with Magalia (then, Dogtown).
</item 41>

<item 42>
Lemmon Valley, Nevada
Lemmon Valley is a census-designated place (CDP) in Washoe County, Nevada, United States. The population was 5,040 at the 2010 census. It is a northern suburb
of the city of Reno and is part of the Reno–Sparks Metropolitan Statistical Area. Prior to 2010 it was listed by the U.S. Census Bureau as part of the Lemmon
Valley–Golden Valley CDP.
</item 42>

<item 43>
State Line Mob
The State Line Mob was an association of criminal elements that operated in the 1950s and 1960s at the Mississippi–Tennessee state line in Alcorn County,
Mississippi, and McNairy County, Tennessee, along U.S. Route 45. The State Line Mob was involved in bootlegging, gambling, prostitution, tourist fleecing,
robbery, and murder. A few of the members were from Phenix City, Alabama, having been displaced from that town when martial law was declared by the Governor and
the Alabama National Guard attempted to clean the town up.
</item 43>

<item 44>
Dillon Beach, California
Dillon Beach is a census-designated place (CDP) in Marin County, California, United States. Dillon Beach is located west of Tomales, at an elevation of 89 feet
(27 m). The population was 283 at the 2010 census. Dillon Beach was named after the founder, George Dillon, who settled there in 1858. The area includes a
public access beach, as well as a private beach resort, the only private beach in California.
</item 44>

<item 45>
KaleidoScoops
KaleidoScoops is an American chain of ice cream shops. It was founded in 1999 by a co-operative of former Baskin-Robbins franchisees after the termination of
their franchises. The chain comprises more than sixty locations in twenty states throughout the U.S.
</item 45>

<item 46>
Pleasant Hill, Nevada County, Arkansas
Pleasant Hill is an unincorporated community in Nevada County, Arkansas, United States. Pleasant Hill is located on Arkansas Highway 19, north-northwest of
Prescott.
</item 46>

<item 47>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 47>

<item 48>
Springfield, Illinois
Springfield's original name was Calhoun, after Senator John C. Calhoun of South Carolina. The land that Springfield now occupies was originally settled by
trappers and traders who came to the Sangamon River in 1818. The settlement's first cabin was built in 1820, by John Kelly. It was located at what is now the
northwest corner of Second Street and Jefferson Street. In 1821, Calhoun became the county seat of Sangamon County due to fertile soil and trading
opportunities. Settlers from Kentucky, Virginia, and as far as North Carolina came to the city. By 1832, Senator Calhoun had fallen out of the favor with the
public and the town renamed itself Springfield after Springfield, Massachusetts. At that time, Springfield, Massachusetts was comparable to modern - day Silicon
Valley -- known for industrial innovation, concentrated prosperity, and the celebrated Springfield Armory. Most importantly, it was a city that had built itself
up from frontier outpost to national power through ingenuity -- an example that the newly named Springfield, Illinois, sought to emulate.
</item 48>

<item 49>
Gold Hill Township, Gallatin County, Illinois
Gold Hill Township is one of ten townships in Gallatin County, Illinois, USA. As of the 2010 census, its population was 1,708 and it contained 811 housing
units.
</item 49>

<item 50>
Gold Hill, North Carolina
Gold Hill is a small unincorporated community in southeastern Rowan County, North Carolina near the Cabarrus County line. It is situated near the Yadkin River
and is served by U.S. Highway 52 and Old Beatty Ford Road. Gold was found in this small town outside Salisbury in the 19th century.
</item 50>

<item 51>
Favre Lake (Nevada)
Favre Lake is a glacial tarn in the Ruby Mountains of Elko County, Nevada, United States. It is within the Ruby Mountains Wilderness, which is administered by
the Ruby Mountains Ranger District of the Humboldt-Toiyabe National Forest. The lake is located at the head of Kleckner Canyon, at approximately , and at an
elevation of 9511 feet (2899 m). It has an area of approximately 19 acres (7.7 hectares), and a depth of up to 45 feet (13.7 m). It is one of the sources of
Kleckner Creek, which after exiting the mountains merges with other streams to form the South Fork of the Humboldt River.
</item 51>

<item 52>
Wheatland, California
Wheatland is the second-largest city by population in Yuba County, California, United States. The population was 3,456 at the 2010 census, up from 2,275 at the
2000 census. Wheatland is located southeast of Marysville.
</item 52>

<item 53>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 53>

<item 54>
Golden Valley, Nevada
Golden Valley is a census-designated place (CDP) in Washoe County, Nevada, United States. The population was 1,556 at the 2010 census. It is a northern suburb
of the city of Reno and is part of the Reno–Sparks Metropolitan Statistical Area. Prior to 2010, it was listed by the U.S. Census Bureau as part of the Lemmon
Valley–Golden Valley CDP.
</item 54>

<item 55>
Gold Creek, Idaho
Gold Creek is an unincorporated community in Shoshone County, Idaho, United States. Gold Creek is located on the St. Joe River southeast of Wallace.
</item 55>

<item 56>
California Golden Seals
The California Golden Seals were a team in the National Hockey League (NHL) from 1967 to 1976. Initially named California Seals, the team was renamed Oakland
Seals partway through the 1967 -- 68 season (on December 8, 1967), and then to California Golden Seals in 1970. The Seals were one of six teams added to the
league as part of the 1967 NHL expansion. Based in Oakland, California, they played their home games at the Oakland -- Alameda County Coliseum Arena. However,
the Seals were never successful at the gate, and eventually moved to Cleveland to become the Cleveland Barons in 1976.
</item 56>

<item 57>
Elliott Bay
Elliott Bay is a part of the Central Basin region of Puget Sound in the U.S. state of Washington that extends southeastward between West Point in the north and
Alki Point in the south. Seattle was founded on this body of water in the 1850s and has since grown to encompass it completely. The waterway it provides to the
Pacific Ocean has served as a key element of the city's economy, enabling the Port of Seattle to become one of the busiest ports in the United States.
</item 57>

<item 58>
The Apple Dumpling Gang
The Apple Dumpling Gang is a 1971 novel by Jack Bickham, about a group of orphaned children during the California gold rush. They encounter a gambler who
reluctantly helps them, as well as a pair of hapless robbers who are after the gold the children have found.
</item 58>

<item 59>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 59>

<item 60>
Shannon Brook
The Shannon Brook, a perennial stream of the Richmond River catchment, is located in Northern Rivers region in the state of New South Wales, Australia.
</item 60>

<item 61>
History of Sacramento, California
The history of Sacramento, California, began with its founding by Samuel Brannan and John Augustus Sutter, Jr. in 1848 around an embarcadero that his father,
John Sutter, Sr. constructed at the confluence of the American and Sacramento Rivers a few years prior.
</item 61>

<item 62>
Tennessee
Tennessee was admitted to the Union on June 1, 1796 as the 16th state. It was the first state created from territory under the jurisdiction of the United States
federal government. Apart from the former Thirteen Colonies only Vermont and Kentucky predate Tennessee's statehood, and neither was ever a federal territory.
The state boundaries, according to the Constitution of the State of Tennessee, Article I, Section 31, stated that the beginning point for identifying the
boundary was the extreme height of the Stone Mountain, at the place where the line of Virginia intersects it, and basically ran the extreme heights of mountain
chains through the Appalachian Mountains separating North Carolina from Tennessee past the Indian towns of Cowee and Old Chota, thence along the main ridge of
the said mountain (Unicoi Mountain) to the southern boundary of the state; all the territory, lands and waters lying west of said line are included in the
boundaries and limits of the newly formed state of Tennessee. Part of the provision also stated that the limits and jurisdiction of the state would include
future land acquisition, referencing possible land trade with other states, or the acquisition of territory from west of the Mississippi River.
</item 62>

<item 63>
List of U.S. states by the number of billionaires
Rank State / Region Number of billionaires California 124 New York 93 Florida 44 5 Illinois 17 Texas 48 5 Connecticut 17 7 Washington 13 11 Pennsylvania 10 15
Wisconsin 9 13 Arizona 9 25 Virginia 5 23 Minnesota 5 9 Colorado 10 10 Massachusetts 10 29 North Carolina 16 Wyoming 9 33 Hawaii 51 Washington, D.C. 8 Michigan
11 12 Tennessee 10 19 New Jersey 8 14 Georgia (U.S. state) 9 24 Oklahoma 5 45 Alaska 0 38 New Hampshire 21 Ohio 6 32 Oregon 22 Arkansas 5 17 Maryland 8 42 Utah
26 Indiana 31 Nebraska 50 Vermont 0 27 Montana 30 Kansas 39 Rhode Island 34 Iowa 40 South Carolina 35 Kentucky 20 Missouri 6 36 Louisiana 43 West Virginia 49
North Dakota 0 28 Idaho 18 Nevada 8 37 Maine 41 South Dakota 47 Mississippi 0 48 New Mexico 0 44 Alabama 0 46 Delaware 0 -- Total United States 525
</item 63>

<item 64>
Mission San Francisco de Asís
Mission San Francisco de Asís, or Mission Dolores, is the oldest surviving structure in San Francisco and the sixth religious settlement established as part of
the California chain of missions. The Mission was founded on October 9, 1776, by Lieutenant José Joaquin Moraga and Francisco Palóu (a companion of Junípero
Serra), both members of the de Anza Expedition, which had been charged with bringing Spanish settlers to Alta (upper) California, and evangelizing the local
Natives, the Ohlone. Some of the Mission's buildings have been turned into business including a print shop, and several saloons.
</item 64>

<item 65>
First Battle of Mesilla
Following the secession of Texas in February 1861 and its joining the Confederacy, a battalion of the 2nd Texas Mounted Rifles under Lieutenant Colonel John R.
Baylor was sent to occupy the series of forts along the western Texas frontier which had been abandoned by the Union Army. Baylor's orders from the Department
of Texas commander, Colonel Earl Van Dorn, allowed him to advance into New Mexico in order to attack the Union forts along the Rio Grande if he thought the
situation called for such measures. Convinced that the Union force at Fort Fillmore would soon attack, Baylor decided to take the initiative and launch an
attack of his own.
</item 65>

<item 66>
Goodrich Corporation
The Goodrich Corporation, formerly the B.F. Goodrich Company, was an American aerospace manufacturing company based in Charlotte, North Carolina. Founded in
Akron, Ohio in 1870 as Goodrich, Tew & Co. by Dr. Benjamin Franklin Goodrich. The company name was changed to the ``B.F. Goodrich Company ''in 1880, to
BFGoodrich in the 1980s, and to`` Goodrich Corporation'' in 2001.
</item 66>

<item 67>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 67>

<item 68>
Browns Valley Township, Big Stone County, Minnesota
Browns Valley Township is a township in Big Stone County, Minnesota, United States. The population was 438 as of the 2000 census.
</item 68>

<item 69>
Mother lode
In the United States, Mother Lode is most famously the name given to a long alignment of hard - rock gold deposits stretching northwest - southeast in the
Sierra Nevada of California. It was discovered in the early 1850s, during the California gold rush. The California Mother Lode is a zone from 1.5 to 6
kilometres (0.93 to 3.73 mi) wide and 190 kilometres (120 mi) long, between Georgetown on the north and Mormon Bar on the south.
</item 69>

<item 70>
Santa Monica, California
Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail.
Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy
organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for
bicycle infrastructure and programming in Los Angeles County.[citation needed]
</item 70>

<item 71>
Browns Valley, Minnesota
As of the census of 2000, there were 690 people, 285 households, and 171 families residing in the city.  The population density was 878.5 people per square mile
(337.2/km²).  There were 317 housing units at an average density of 403.6 per square mile (154.9/km²).  The racial makeup of the city was 82.61% White, 15.80%
Native American, 0.43% Asian, 0.14% Pacific Islander, 0.14% from other races, and 0.87% from two or more races. Hispanic or Latino of any race were 1.74% of the
population.
</item 71>

<item 72>
South Beach, Florida
South Beach is a census-designated place (CDP) on Orchid Island in Indian River County, Florida, United States. The population was 3,501 at the 2010 census. It
is ranked tenth in Florida locations by per capita income as of 2010.
</item 72>

<item 73>
Coldspring House
Coldspring House is an unincorporated locality and former roadhouse on the Cariboo Wagon Road in the Cariboo Country of the Central Interior of British
Columbia, Canada. Located just east of the confluence of Lightning Creek and the Swift River between Quesnel and Barkerville along that route. Only 8 km east
along that road from Cottonwood House, another roadhouse still operating as a store and campground today, as well as a provincial heritage property with a small
museum. Just farther along the route, which is today's BC Highway 26, is Beaver Pass House. All date from the era of the Cariboo Gold Rush and were busy
stopping places for travellers going to and from the goldfields.
</item 73>

<item 74>
Nicholas Carriger Estate
The Nicholas Carriger Estate (16-acre) is a collection of buildings located in Sonoma, California, United States. The estate consists of three buildings: the
main house built in 1847, a small house, which is a replica of the main house, built in 1860, and a winery, built in 1875. The main house and the Little
Carriger house fall in the architectural Greek revival style. There also is a locally quarried "candy rock" stone small building next to the main house that may
have been used as an ice house. The everflowing Yulupa Spring, which supplied water to the houses and is still flowing, is a short walk along a hillside pathway
from the main house. In 1979 the estate was designated a California Historical Landmark, and in 2001, it was added to the National Register of Historic Places.
</item 74>

<item 75>
Mesquite, Nevada
Mesquite is a U.S. city in Clark County, Nevada, adjacent to the Arizona state line and 80 miles (130 km) northeast of Las Vegas on Interstate 15. As of 2015,
the United States Census estimates that the city had a population of 17,496. The city is located in the Virgin River valley adjacent to the Virgin Mountains in
the northeastern part of the Mojave Desert. It is home to a growing retirement community, as well as several casino resorts and golf courses.
</item 75>

<item 76>
Red Bull
In 1992 the product expanded to international markets: Hungary and Slovenia. It entered the United States via California in 1997 and the Middle East in 2000. In
2008, Forbes magazine listed both Chaleo and Mateschitz as the 250th richest people in the world with an estimated net worth of US $4 billion.
</item 76>

<item 77>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 77>

<item 78>
Klondike Gold Rush
The Klondike Gold Rush was a migration by an estimated 100,000 prospectors to the Klondike region of the Yukon in north - western Canada between 1896 and 1899.
Gold was discovered there by local miners on August 16, 1896, and, when news reached Seattle and San Francisco the following year, it triggered a stampede of
prospectors. Some became wealthy, but the majority went in vain. It has been immortalized in photographs, books, films, and artifacts.
</item 78>

<item 79>
Baskin-Robbins Australia
Baskin-Robbins Australia is a wholly owned and operated subsidiary of Dunkin' Brands, the parent company of Baskin-Robbins and Dunkin' Donuts. Baskin-Robbins is
the global chain of ice cream parlors founded by Burt Baskin and Irv Robbins in 1945. There are now more than 6,700 Baskin-Robbins restaurants around the world.
</item 79>

<item 80>
San Francisco Bay Area
The ``East Bay ''is the densest region of the Bay Area outside of San Francisco and includes cities and towns in Alameda and Contra Costa counties, centered
around Oakland. As one of the larger subregions, the East Bay includes a variety of enclaves, including the suburban Tri-Valley area and the highly urban
western part of the subregion that runs alongside the bay. The`` Peninsula'' subregion includes the cities and towns on the San Francisco Peninsula, excluding
the titular city of San Francisco. Its eastern half, which runs alongside the Bay, is highly populated while its less populated western coast traces the
coastline of the Pacific Ocean and is known for its open space and hiking trails. Roughly coinciding with the borders of San Mateo county, it also includes the
northwestern Santa Clara county cities of Palo Alto, Mountain View, and Los Altos. The ``South Bay ''includes all of the rest of the cities in Santa Clara
county, centered around San Jose, the largest city in Northern California. It is roughly synonymous with Silicon Valley due to its high concentration of tech
companies, although the industry also has a significant presence in the rest of the Bay Area.
</item 80>

<item 81>
Black Hills Gold Rush
The Black Hills Gold Rush took place in Dakota Territory in the United States. It began in 1874 following the Custer Expedition and reached a peak in 1876-77.
</item 81>

<item 82>
Territorial evolution of the United States
Regarding internal borders, while territories could shift wildly in size, once established a state has commonly remained within its borders, barring small
changes due to river shifts. Only four states - Maine, Kentucky, Vermont, and West Virginia - have been created from land claimed by another state; all of the
others were created from territories or directly from acquisitions. The last state of the contiguous United States, commonly called the ``lower 48, ''was
admitted in 1912; the fiftieth and most recent state was admitted in 1959.
</item 82>

<item 83>
Salt Lake City
The Mormon pioneers organized a new state called Deseret and petitioned for its recognition in 1849. The United States Congress rebuffed the settlers in 1850
and established the Utah Territory, vastly reducing its size, and designated Fillmore as its capital city. Great Salt Lake City replaced Fillmore as the
territorial capital in 1858, and the name was later abbreviated to Salt Lake City. The city's population continued to swell with an influx of Mormon converts
and Gold Rush gold seekers, making it one of the most populous cities in the American Old West.
</item 83>

<item 84>
Eureka Marsh
Eureka Marsh ("previously known as Palco Marsh") is an area adjacent to Humboldt Bay on the coast of the Pacific Ocean in Humboldt County, California.
</item 84>

<item 85>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 85>

<item 86>
Snettisham, Juneau
Snettisham is a locale and former populated place in the City and Borough of Juneau, Alaska, United States. Based on the mainland coast of Stephens Passage, it
is southeast of the city of Juneau. The area was named by George Vancouver in 1794; the bay on which Snettisham was located (Port Snettisham) was named for the
town of Snettisham in England. It was established as a gold- and silver-mining camp around 1895, its operations being linked to those in the immediate Juneau
area, and it remained a small harbor village until 1926. The United States Department of the Treasury designated Snettisham as one of several of Alaska's
"special" landing places for vessels carrying "coal, salt, railroad iron, and other like items in bulk". The designation was meant to encourage the construction
of facilities to accommodate these shipments, thus stimulating creation and growth of local businesses.
</item 86>

<item 87>
Bayview, Humboldt County, California
Bayview (also, Bay View) is a census-designated place (CDP) located adjacent to the City of Eureka in Humboldt County, California, United States. The population
was 2,510 at the 2010 census, up from 2,359 at the 2000 census. Many locals consider this area as part of "Pine Hill."
</item 87>

<item 88>
Banana production in the United States
The first commercial banana farm in the United States was established in Florida, near Silver Lake, in 1876. A number of independent banana farms and cultivars
have been located in a number of areas, reaching as far north as the southern Midwest and Ohio river, where wild banana trees can be found along the banks of
the Ohio at far southern Illinois, Indiana, and Missouri, just north of Kentucky. This region equates roughly with the northernmost terminus of the subtropical
crop - growing region of the US, which ends at about Cincinnati, Ohio, and further east in cities and locations such as Philadelphia, Pennsylvania, New York
City and Long Island in New York, and coastal regions of southern New England. Banana growth further west along this ecological transition line, such as in
central to northern Missouri and northern Kansas / far southern Nebraska is highly dubious and uncertain, due to extreme temperature fluctuations and an
increase in aridity.
</item 88>

<item 89>
Huntington Lake
Huntington Lake is a reservoir in Fresno County, California on Big Creek, located in the Sierra Nevada at an elevation of 2,120 meters (6955 ft). Several
smaller streams also flow into the lake and it receives additional water from the underground tunnels of Southern California Edison's Big Creek hydroelectric
project. Water from the lake flows into Big Creek, but some is diverted by underground tunnels to the Eastwood Powerhouse, which discharges into Shaver Lake.
</item 89>

<item 90>
Snoma Finnish Cemetery
The Snoma Finnish Cemetery is a cemetery located about 3.5 miles southeast of Fruitdale, in Butte County, South Dakota, United States. In 1885, a small Finnish
community called Snoma was founded nearby, and the residents built the cemetery. It was added to the National Register of Historical Places on November 13,
1985.
</item 90>

<item 91>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 91>

<item 92>
Cascade City
Cascade City or Cascade was a Canadian Pacific Railway construction era boom town in the Boundary Country of the West Kootenay region of British Columbia,
Canada. Because of its location near the Canada–United States border, it was also called the "Gateway to the Boundary Country".
</item 92>

<item 93>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 93>

<item 94>
Arizona
Arizona ( (listen); Navajo: Hoozdo Hahoodzo Navajo pronunciation: [xòːztò xɑ̀xòːtsò]; O'odham: Alĭ ṣonak Uto-Aztecan pronunciation: [ˡaɺi ˡʂonak]) is a state in
the southwestern region of the United States. It is also part of the Western and the Mountain states. It is the sixth largest and the 14th most populous of the
50 states. Its capital and largest city is Phoenix. Arizona shares the Four Corners region with Utah, Colorado, and New Mexico; its other neighboring states are
Nevada and California to the west and the Mexican states of Sonora and Baja California to the south and southwest.
</item 94>

<item 95>
Richmond, Virginia
Auto racing is also popular in the area. The Richmond International Raceway (RIR) has hosted NASCAR Sprint Cup races since 1953, as well as the Capital City 400
from 1962 − 1980. RIR also hosted IndyCar's Suntrust Indy Challenge from 2001 − 2009. Another track, Southside Speedway, has operated since 1959 and sits just
southwest of Richmond in Chesterfield County. This .333-mile (0.536 km) oval short-track has become known as the "Toughest Track in the South" and "The Action
Track", and features weekly stock car racing on Friday nights. Southside Speedway has acted as the breeding grounds for many past NASCAR legends including
Richard Petty, Bobby Allison and Darrell Waltrip, and claims to be the home track of NASCAR superstar Denny Hamlin.
</item 95>

<item 96>
Red Bull
In 1992, the product expanded to international markets: Hungary and Slovenia. It entered the United States via California in 1997 and the Middle East in 2000.
In 2008, Forbes magazine listed both Chaleo and Mateschitz as the 250th richest people in the world with an estimated net worth of US $4 billion.
</item 96>

<item 97>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 97>

<item 98>
California Golden Seals
The California Golden Seals were a professional ice hockey club that competed in the National Hockey League (NHL) from 1967 to 1976. Initially named the
California Seals, the team was renamed the Oakland Seals partway through the 1967–68 season (on December 8, 1967) and then to the California Golden Seals in
1970, after two games as the Bay Area Seals. The Seals were one of six teams added to the league as part of the 1967 NHL expansion. Based in Oakland,
California, they played their home games at the Oakland–Alameda County Coliseum Arena. The Seals were never successful at the gate, qualifying for the
postseason in only two of their nine seasons and failing to obtain a winning record in each, and eventually moved to Cleveland to become the Cleveland Barons in
1976. They are the only franchise from the 1967 expansion to not reach the Stanley Cup Finals.
</item 98>

<item 99>
Wilton Candy Kitchen
Wilton Candy Kitchen is a combination ice cream parlor, soda fountain and confectionery store located in Wilton, Iowa, United States. The two-story wood frame
building has a gable roof that is obstructed on the main facade by a false front. It retains its interior from 1922. The shop was founded in 1867, and it is
considered to be the oldest continuing business of its type in the United States. The business was bought by Gus Nopoulos, a Greek immigrant who worked in his
uncle's candy store in Davenport, Iowa before he bought this store in 1910 with Nick Parros. The building already contained the candy making equipment, a soda
fountain, and other furnishings. In 1913 Nopoulos bought the building and bought out his partner. The tin ceiling was installed in 1915. He acquired the
interior furnishings from the Elite Confectionery in Davenport and had them installed here in 1922. Gus Nopoulos continued to be involved with the shop until
his death in 1983. His son George and daughter-in-law Thelma were also involved in the operation of the business.
</item 99>

<item 100>
Montana
Montana i/mɒnˈtænə/ is a state in the Western region of the United States. The state's name is derived from the Spanish word montaña (mountain). Montana has
several nicknames, although none official, including "Big Sky Country" and "The Treasure State", and slogans that include "Land of the Shining Mountains" and
more recently "The Last Best Place". Montana is ranked 4th in size, but 44th in population and 48th in population density of the 50 United States. The western
third of Montana contains numerous mountain ranges. Smaller island ranges are found throughout the state. In total, 77 named ranges are part of the Rocky
Mountains.
</item 100>
=== END ITEM id=d089d99c21e6273d ===
