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

This file has 3 items.

=== ITEM id=adb88137d8d1c969 ===
Gold sentences and facts:
Sentence 0: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 0.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 0.1: The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia.
  Fact 0.2: From the mid-18th century, the Al Saud, imbued with the religious zeal of the Wahhabi Islamic movement, became aggressively expansionist.
  Fact 0.3: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 0.4: Between 1902 and 1927, the Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 0.5: The wars of conquest by Abdulaziz resulted in his establishing the Kingdom of Saudi Arabia in 1930.
Sentence 1: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 1.0: Israel is a country in the Middle East.
  Fact 1.1: Israel's official name is the State of Israel.
  Fact 1.2: Israel is on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea.
  Fact 1.3: Israel has land borders with Lebanon to the north and Syria to the northeast.
  Fact 1.4: Israel has a land border with Jordan on the east.
  Fact 1.5: Israel borders the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 1.6: Israel has a land border with Egypt to the southwest.
  Fact 1.7: Israel contains geographically diverse features within its relatively small area.
  Fact 1.8: Israel's economy and technology center is Tel Aviv.
  Fact 1.9: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 1.10: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 1.11: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 1.12: Of Israel's population, 74.7% were Jewish, 20.8% Arab and 4.5% others.
Sentence 2: Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
  Fact 2.0: Kharg Island is a continental island in the Persian Gulf belonging to Iran.
  Fact 2.1: Kharg Island is located off the coast of Iran and northwest of the Strait of Hormuz.
  Fact 2.2: Kharg Island is administered by the adjacent coastal Bushehr Province.
  Fact 2.3: Kharg Island provides a sea port for the export of oil.
  Fact 2.4: Kharg Island extends Iranian territorial sea claims into the Persian Gulf oil fields.
  Fact 2.5: Kharg, the only city in the Kharg District, is located on Kharg Island.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea, north of Yemen.
  Fact 3.3: The Kingdom of Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal.
  Fact 3.4: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 3.5: Most of the Kingdom of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.6: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.7: Because the boundaries are undefined, the exact size of the Kingdom of Saudi Arabia remains unknown.
  Fact 3.8: The Saudi government estimates the kingdom's area at 2,217,949 square kilometres.
  Fact 3.9: Other reputable estimates of the kingdom's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 3.10: Less than 1% of the total area of the Kingdom of Saudi Arabia is suitable for cultivation.
  Fact 3.11: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.

Retrieved items:
<item 1>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 1>

<item 2>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 2>

<item 3>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 3>

<item 4>
Thomson Islet
Thomson Islet is an island a few hundred ms east of Tern Cliffs and the Jardine River Resource Reserve Jardine River National Park in the Great Barrier Reef
Marine Park Queensland, Australia, in the Cape York Peninsula about southeast of Bamaga.
</item 4>

<item 5>
Fish Islands
The Fish Islands () are a group of small islands lying in the northern part of the entrance to Holtedahl Bay, off the west coast of Graham Land, Antarctica.
They were discovered and named by the British Graham Land Expedition, 1934–37, under John Rymill.
</item 5>

<item 6>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 6>

<item 7>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 7>

<item 8>
Traub Glacier
Traub Glacier is a glacier on Greenwich Island in the South Shetland Islands, Antarctica extending 2.5 km in northwest-southeast direction and 4 km in
southwest-northeast direction and draining the east slopes of Dryanovo Heights to flow eastwards into Discovery Bay.
</item 8>

<item 9>
East Redonda Island
East Redonda Island is a coastal island in British Columbia, Canada, part of the Discovery Islands archipelago. It lies just to the north of Desolation Sound
Marine Park, which is located off the north end of the Malaspina Peninsula at the mouth of Toba Inlet within Electoral Area C of the Strathcona Regional
District.
</item 9>

<item 10>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 10>

<item 11>
Gazit
Gazit () is a kibbutz in northern Israel. Located in the Galilee, it falls under the jurisdiction of Jezreel Valley Regional Council. In it had a population of
.
</item 11>

<item 12>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 12>

<item 13>
Scott Island (Nunavut)
Scott Island is an uninhabited island in the Qikiqtaaluk Region of Nunavut, Canada. It is located in Baffin Bay, off the eastern coast of Baffin Island, in the
middle of Scott Inlet, north of the confluence of Clark Fiord and Gibbs Fiord which embrace Sillem Island.
</item 13>

<item 14>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 14>

<item 15>
Kharg, Iran
Kharg (; also Romanized as Khārk) is a city in and capital of Kharg District, in Bushehr County, Bushehr Province, Iran. At the 2006 census, its population was
8,196, in 1,963 families. Kharg is located on Kharg Island in the Persian Gulf.
</item 15>

<item 16>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 16>

<item 17>
Rock Island (Nunavut)
Rock Island is an uninhabited island in the Qikiqtaaluk Region of Nunavut, Canada. It is located in Davis Strait, southeast of Baffin Island's Cumberland
Peninsula and north of Auyuittuq National Park Reserve. Other islands in the immediate vicinity include Kekertaluk Island, Nedlukseak Island, Nudlung Island,
Pilektuak Island, and Satigsun Island.
</item 17>

<item 18>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 18>

<item 19>
Hargrave River (Nunavut)
The Hargrave River is a river in the Arctic Ocean drainage basin in Kitikmeot Region, Nunavut, Canada. It is on the Kent Peninsula, and has its mouth on Dease
Strait.
</item 19>

<item 20>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 20>
=== END ITEM id=adb88137d8d1c969 ===

=== ITEM id=5cb35deb581b1a55 ===
Gold sentences and facts:
Sentence 0: The Parramatta River is an intermediate tide dominated, drowned valley estuary located in Sydney, New South Wales, Australia. With an average depth of , the Parramatta River is the main tributary of Sydney Harbour, a branch of Port Jackson. Secondary tributaries include the smaller Lane Cove and Duck rivers.
  Fact 0.0: The Parramatta River is an intermediate tide dominated, drowned valley estuary.
  Fact 0.1: The Parramatta River is located in Sydney, New South Wales, Australia.
  Fact 0.2: The Parramatta River has an average depth, but the sentence gives no value.
  Fact 0.3: The Parramatta River is the main tributary of Sydney Harbour.
  Fact 0.4: Sydney Harbour is a branch of Port Jackson.
  Fact 0.5: The Lane Cove River is a secondary tributary of the Parramatta River.
  Fact 0.6: The Duck River is a secondary tributary of the Parramatta River.
  Fact 0.7: The Lane Cove and Duck rivers are smaller than the main tributary.
Sentence 1: Toongabbie Creek, an urban watercourse that is part of the Parramatta River catchment, is located in Greater Western Sydney, New South Wales, Australia.
  Fact 1.0: Toongabbie Creek is an urban watercourse.
  Fact 1.1: Toongabbie Creek is part of the Parramatta River catchment.
  Fact 1.2: Toongabbie Creek is located in Greater Western Sydney, New South Wales, Australia.

Retrieved items:
<item 1>
Susan Island Nature Reserve
The Susan Island Nature Reserve is a protected nature reserve containing Susan Island, a river island, that is located in the mouth of the Clarence River, in
the Northern Rivers region of New South Wales in eastern Australia. The reserve is situated near . The island and reserve is a rare example of sub tropical
lowland rainforest.
</item 1>

<item 2>
Kiewa River
The river rises near Clover Power Station, on the slopes of Mount Bogong, the highest mountain in Victoria at . The main river is formed by the confluence of
the Kiewa River East branch and West Kiewa River. The Kiewa River flows generally north northwest, joined by eleven minor tributaries, towards its confluence
with the Murray River, southeast of Albury and east of Wodonga. The main river descends over its course, sedately through cleared farming country downstream of
Mount Beauty; while the West Kiewa River descends over its course, in near-pristine ash and peppermint forest country where the flow is swift, upstream of the
town of Mount Beauty.
</item 2>

<item 3>
Potomac River
The Potomac River (/ pəˈtoʊmək / (listen)) is located along the mid-Atlantic Ocean coast of the United States and flows into the Chesapeake Bay. The river (main
stem and North Branch) is approximately 405 miles (652 km) long, with a drainage area of about 14,700 square miles (38,000 km). In terms of area, this makes the
Potomac River the fourth largest river along the Atlantic coast of the United States and the 21st largest in the United States. Over 5 million people live
within the Potomac watershed.
</item 3>

<item 4>
Mud Run (Green Creek tributary)
Mud Run is a tributary of Green Creek in Columbia County, Pennsylvania, in the United States. It is long and flows through Greenwood Township. The stream's
watershed has an area of 13.3 square miles and is located in Greenwood Township, Orange Township, and Mount Pleasant Township. The stream is in the ridge and
valley physiographic province. Its annual load of sediment is . The Kramer Covered Bridge crosses the stream.
</item 4>

<item 5>
Lake Urana Nature Reserve
The Lake Urana Nature Reserve is a protected nature reserve situated adjacent to Lake Urana, a salt lake, that is located in the Riverina region of New South
Wales in eastern Australia. The reserve is situated near the rural locality of . The lake is shallow and intermittently filled by flooding that forms in a
natural depression. The lake fills every 10 to 20 years and retains water for several years; with no natural outflow, it is drained via evaporation.
</item 5>

<item 6>
Botanie Valley
Botanie Valley is in British Columbia's southern interior near Lytton. It is a traditional food source for the Nlaka'pamux people. The name itself means
"covering" possibly referring to the abundant plant life covering the area. Botanie Creek enters the Thompson River a few kilometres upstream of its confluence
with the Fraser River, making Botanie the Thompson River's last tributary.
</item 6>

<item 7>
Mount Ginini
The summit of the mountain is located within the ACT, and is the third highest mountain in the Territory. The ACT portion of the mountain is located in Bimberi
Nature Reserve and Namadgi National Park and the NSW portion in Kosciuszko National Park. It is often climbed by bushwalkers from Corin Dam, as it is a few
hours' hike. The mountain is close to the Ginini Flats Wetlands Ramsar Site.
</item 7>

<item 8>
Sydney Harbour Bridge
Sydney Harbour Bridge Coordinates 33 ° 51 ′ 08 ''S 151 ° 12 ′ 38'' E ﻿ / ﻿ 33.85222 ° S 151.21056 ° E ﻿ / - 33.85222; 151.21056 Coordinates: 33 ° 51 ′ 08 ''S
151 ° 12 ′ 38'' E ﻿ / ﻿ 33.85222 ° S 151.21056 ° E ﻿ / - 33.85222; 151.21056 Carries Bradfield Highway North Shore railway line 1 pedestrian way 1 cycleway
Crosses Port Jackson (Sydney Harbour) Locale Sydney, Australia (Map) Official name Sydney Harbour Bridge Owner Government of New South Wales Maintained by Roads
and Maritime Services Heritage status Historic listed place Australian Heritage Database 105888 Preceded by Gladesville Bridge Characteristics Design Through
arch bridge Total length 1,149 m (3,770 ft) Width 48.8 m (160 ft) Height 134 m (440 ft) Longest span 503 m (1,650 ft) No. of spans Clearance below 49 m (161 ft)
at mid-span No.
</item 8>

<item 9>
Sydney Harbour Bridge
of spans Clearance below 49 m (161 ft) at mid-span No. of lanes 8 Rail characteristics No. of tracks Track gauge 1,435 mm (4 ft 8 ⁄ in) standard gauge
Electrified 1500 V DC overhead History Constructed by Dorman Long & Co Construction start 28 July 1923 (1923 - 07 - 28) Construction end 19 January 1932 (1932 -
01 - 19) Inaugurated 19 March 1932 (1932 - 03 - 19) Opened 19 March 1932 (1932 - 03 - 19) Statistics Toll Time of day tolling (southbound only) Sydney Harbour
Bridge Location in Sydney
</item 9>

<item 10>
Lostock Dam
Lostock Dam is a minor rockfill and clay core embankment dam with a concrete lined, flip bucket spillway across the Paterson River upstream of the village of
East Gresford in the Hunter region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply and conservation. Mini
hydro-power facilities were retrofitted in 2010. The impounded reservoir is also called Lostock Dam.
</item 10>

<item 11>
West Branch Run
West Branch Run (also known as West Branch Little Fishing Creek ) is a tributary of Little Fishing Creek in Lycoming County and Columbia County, in
Pennsylvania, in the United States. It is approximately long and flows through Jordan Township, Lycoming County and . The area of the stream's watershed is .
The stream's only named tributary is Shingle Run. West Branch Run flows through a valley known as California Hollow, which is listed as a "locally significant
site" on the Columbia County Natural Areas Inventory. The Shoemaker Covered Bridge also crosses the stream, as does at least one other bridge in Lycoming
County.
</item 11>

<item 12>
Taggerty River
The Taggerty River, a minor inland perennial river of the Goulburn Broken catchment, part of the Murray-Darling basin, is located in the lower South Eastern
Highlands bioregion and Northern Country/North Central regions of the Australian state of Victoria. The headwaters of the Taggerty River rise on the
northwestern slopes of the Yarra Ranges, below Lake Mountain and descend to flow into the Steavenson River near .
</item 12>

<item 13>
Dark Run
Dark Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through Union Township.
The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class D Wild Trout Waters. Eight species of
fish inhabit the stream. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the main soil is the Leck Kill soil. The stream
has several unnamed tributaries.
</item 13>

<item 14>
Rhine
The flow of cold, gray mountain water continues for some distance into the lake. The cold water flows near the surface and at first doesn't mix with the warmer,
green waters of Upper Lake. But then, at the so-called Rheinbrech, the Rhine water abruptly falls into the depths because of the greater density of cold water.
The flow reappears on the surface at the northern (German) shore of the lake, off the island of Lindau. The water then follows the northern shore until Hagnau
am Bodensee. A small fraction of the flow is diverted off the island of Mainau into Lake Überlingen. Most of the water flows via the Constance hopper into the
Rheinrinne ("Rhine Gutter") and Seerhein. Depending on the water level, this flow of the Rhine water is clearly visible along the entire length of the lake.
</item 14>

<item 15>
Bardwell Creek
Bardwell Creek, an urban watercourse of the Cooks River catchment, is located in the southern suburbs of Sydney, in New South Wales, Australia.
</item 15>

<item 16>
Allegheny River
The Allegheny River (/ ˌæləˈɡeɪni / AL - ə - GAY - nee) is a principal tributary of the Ohio River; it is located in the Eastern United States. The Allegheny
River joins with the Monongahela River to form the Ohio River at the ``Point ''of Point State Park in Downtown Pittsburgh, Pennsylvania. The Allegheny River is,
by volume, the main headstream of the Ohio River.
</item 16>

<item 17>
Thredbo River
The Thredbo River, a perennial river of the Snowy River catchment, is located in the Snowy Mountains region of New South Wales, Australia.
</item 17>

<item 18>
Maria River (Australia)
Maria River, a watercourse of the Hastings River catchment, is located in the Mid North Coast region of New South Wales, Australia.
</item 18>

<item 19>
Catherine Creek
Catherine Creek is a creek in northeastern Oregon, United States. A tributary of the Grande Ronde River, it is the second-longest stream in the Grande Ronde
Valley. Originating in the foothills of the Wallowa Mountains, it flows generally northwest through Catherine Creek State Park and the city of Union before
joining the river.
</item 19>

<item 20>
Shark River Inlet
The Shark River Inlet is an inlet that connects the Atlantic Ocean with the Shark River, located entirely in Monmouth County, New Jersey, United States. The
Shark River Inlet acts as a border between the towns of Belmar and Avon-by-the-Sea at the Atlantic Ocean. The Shark River Inlet is the only river inlet
exclusively in Monmouth County that drains directly into the Atlantic Ocean; the Shrewsbury and Navesink rivers drain into Sandy Hook Bay (part of the much
larger Lower New York Bay), and the Manasquan River is shared with Ocean County.
</item 20>

<item 21>
Wangat River
Wangat River, a perennial river of the Hunter River catchment, is located in the Hunter region of New South Wales, Australia.
</item 21>

<item 22>
Briar Creek (Susquehanna River tributary)
Briar Creek is a tributary of the Susquehanna River in Columbia County, Pennsylvania, in the United States. It is in length. The stream has a watershed area of
33.0 square miles. It flows through Briar Creek Township and the borough of Briar Creek. The area near the creek was originally inhabited by the Lenni Lenape
and the Shawanese. European settlers arrived in the 1770s.
</item 22>

<item 23>
Thomson Islet
Thomson Islet is an island a few hundred ms east of Tern Cliffs and the Jardine River Resource Reserve Jardine River National Park in the Great Barrier Reef
Marine Park Queensland, Australia, in the Cape York Peninsula about southeast of Bamaga.
</item 23>

<item 24>
Ngaruroro River
The Ngaruroro is one of several rivers that helped form the alluvial Heretaunga Plains at the south end of the coast of Hawke Bay. The course of the Ngaruroro
has changed several times, originally flowing down what is now the Clive River. It changed to much of its present course in 1867 during a major flood. In 1969,
the bottom 4 km of river was diverted more directly to the coast (near Pakowhai Road) in an effort to reduce flooding. The Karamu and Clive remain as rivers,
but drain a smaller catchment.
</item 24>

<item 25>
Ngunguru River
The Ngunguru River is a river of the Northland Region of New Zealand's North Island. It initially flows southwest before turning east to flow into a long, wide
estuary which empties into Ngunguru Bay to the northwest of Whangarei. The town of Ngunguru sits on the estuary's north bank at its opening to the bay.
</item 25>

<item 26>
Mummel River
Mummel River, a watercourse of the Manning River catchment, is located in the Northern Tablelands and Mid North Coast districts of New South Wales, Australia.
</item 26>

<item 27>
Shannon Brook
The Shannon Brook, a perennial stream of the Richmond River catchment, is located in Northern Rivers region in the state of New South Wales, Australia.
</item 27>

<item 28>
Munmurra River
Munmurra River, a perennial river of the Hunter River catchment, is located in the Upper Hunter region of New South Wales, Australia.
</item 28>

<item 29>
Defot Creek
Defot Creek is a creek located in the Stikine Region of British Columbia. The creek is a tributary of the west fork of the Canyon River. Defot Creek is located
north west of Dease Lake. The creek came to prominence when John Defot discovered gold there in 1878. Two hundred miners moved into the region and created a
camp called Defot. Defot was mined using wing damming and sluicing. By 1880 fewer than 40 miners remained at the creek as the gold supply dwindled.
</item 29>

<item 30>
Crows Nest, Queensland
Crows Nest is a town in the Darling Downs region of Queensland, Australia. The town is located on the New England Highway, from the state capital, Brisbane and
from the nearby city of Toowoomba. It is within the Toowoomba Region local government area. At the 2016 Census, Crows Nest had a population of 2,160.
</item 30>

<item 31>
Oxley River
Oxley River, a perennial river of the Tweed River catchment, is located in the Northern Rivers region of New South Wales, Australia.
</item 31>

<item 32>
Little Yoho River
The Little Yoho River is a short river in British Columbia that flows east from Kiwetinok Lake, which is the highest named lake in Canada, and into the Yoho
River about upstream from the mouth of the creek that Takakkaw Falls is on. It is probably best known for Laughing Falls, an impressive plunge just above the
river’s mouth that is seen on the way to Twin Falls.
</item 32>

<item 33>
Doubtful Creek
Doubtful Creek, formerly known as Doubtful River, a watercourse that is part of the Murrumbidgee catchment within the Murray–Darling basin, is located in the
Snowy Mountains district of New South Wales, Australia.
</item 33>

<item 34>
Glenfield, New South Wales
Glenfield is a suburb of Sydney, in the state of New South Wales, Australia. Glenfield is located 36 kilometres south-west of the Sydney central business
district, in the local government areas of the City of Campbelltown and is part of the Outer Rim Territories.
</item 34>

<item 35>
Little Crooked Run
Little Crooked Run is a tributary of Tomhicken Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North
Union Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. The
main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pottsville Formation and the main soil is the Hazleton soil.
</item 35>

<item 36>
Mitta Mitta River
Mitta Mitta River, a perennial river and a direct tributary of the Murray River within the Murray-Darling basin, is located in the alpine district of Victoria,
Australia.
</item 36>

<item 37>
Wonnangatta River
The Wonnangatta River is a perennial river of the Mitchell River catchment, located in the Alpine and East Gippsland regions of the Australian state of
Victoria.
</item 37>

<item 38>
Chaffey Dam
Chaffey Dam is a minor ungated rock fill with clay core embankment dam with an uncontrolled "morning glory" spillway across the Peel River, located upstream of
the city of Tamworth, in the New England region of New South Wales, Australia. The dam's purpose includes flood mitigation, irrigation, water supply, and water
conservation.
</item 38>

<item 39>
Merrygoen
Merrygoen is a small township in north-western New South Wales, Australia. The town is a junction point between railway lines to Troy Junction on the Coonamble
railway line, and the Gwabegar railway line. The railway station is now closed, however wheat silos and several sidings remain in use. Merrygoen is in the Gap
to Dubbo section of the Intrastate Network managed by the Australian Rail Track Corporation.
</item 39>

<item 40>
Little River (Wingecarribee)
The Little River, a watercourse that is part of the Hawkesbury-Nepean catchment, is located in the Southern Highlands region of New South Wales, Australia.
</item 40>

<item 41>
Blaxland Creek
Blaxland Creek rises in the western suburbs of Sydney, about east south-east of and flows generally north by east, and then north-east by east before reaching
its confluence with South Creek, in the suburb of . The creek has a course of approximately .
</item 41>

<item 42>
Nambucca River
Nambucca River rises below Killiekrankie Mountain on the Dorrigo Plateau, part of the Great Dividing Range, and flows generally east southeast, joined by four
tributaries including Taylors Arm, before reaching its mouth at the Tasman Sea of the South Pacific Ocean, at Nambucca Heads. The river descends over its
course; adjacent to the towns of Bowraville, Macksville and Nambucca Heads.
</item 42>

<item 43>
Swampy Plain River
Swampy Plain River (and in some places Swampy Plains River), a perennial stream that is part of the Murray catchment within the Murray–Darling basin, is located
in the Snowy Mountains bioregion of New South Wales, Australia.
</item 43>

<item 44>
Eden Creek
The Eden Creek, a perennial stream of the Richmond River catchment, is located in Northern Rivers region in the state of New South Wales, Australia.
</item 44>

<item 45>
Toongabbie Creek
Toongabbie Creek, an urban watercourse that is part of the Parramatta River catchment, is located in Greater Western Sydney, New South Wales, Australia.
</item 45>

<item 46>
Willamette River
The Willamette River ( ) is a major tributary of the Columbia River, accounting for 12 to 15 percent of the Columbia's flow. The Willamette's main stem is long,
lying entirely in northwestern Oregon in the United States. Flowing northward between the Oregon Coast Range and the Cascade Range, the river and its
tributaries form the Willamette Valley, a basin that contains two-thirds of Oregon's population, including the state capital, Salem, and the state's largest
city, Portland, which surrounds the Willamette's mouth at the Columbia.
</item 46>

<item 47>
Black Creek (Toronto)
Black Creek is a river in the Golden Horseshoe region of Ontario, Canada. It flows from the city of Vaughan in Regional Municipality of York to the Humber River
in Toronto. Black Creek is smaller than most of the waterways in the Greater Toronto Area.
</item 47>

<item 48>
Staaten River
The river rises of the western slopes of the Great Dividing Range approximately west of Cairns. The river flows generally northwest to the Staaten River
National Park and then west, joined by eleven minor tributaries before reaching its mouth and emptying into the Gulf of Carpentaria. From source to mouth the
river's waters overflow into intertwining lagoons that create an enormous wetland sanctuary for a vast array of unique wildlife and plants. When the rains of
the wet season cease, the Staaten River retreats from the floodplains and wetlands and becomes little more than a thread trickling down wide sand banks and a
string of important lagoon refuges. The river descends over its course.
</item 48>

<item 49>
Mount Townsend
Mount Townsend, a mountain in the Main Range of the Great Dividing Range, is located in the Snowy Mountains region of New South Wales, Australia.
</item 49>

<item 50>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 50>

<item 51>
Boomi River
The Boomi River, an anabranch of the Barwon River and part of the Macintyre catchment within the Murray–Darling basin, is located in the north–western slopes
region of New South Wales, flowing downstream into the South Downs region of Queensland, Australia.
</item 51>

<item 52>
Coles Creek (Pennsylvania)
Coles Creek (also known as Cole's Creek) is a tributary of Fishing Creek, in Columbia County, Pennsylvania and Sullivan County, Pennsylvania, in the United
States. It is long and is the first named tributary of Fishing Creek downstream of where East Branch Fishing Creek and West Branch Fishing Creek meet to form
Fishing Creek. The creek is on the edge of Columbia County and parts of its watershed are in Luzerne County.
</item 52>

<item 53>
Tijuana River
The Arroyo de las Palmas, the main tributary of the Tijuana River, flows out of the mountains to the east into the reservoir behind the Abelardo L. Rodríguez
Dam. Downstream from the Rodríguez Dam, water flows through Tijuana in a concrete channel to the international border; there it continues west through the
Tijuana River Valley for a distance of about nine miles to the estuary and then to the Pacific Ocean.
</item 53>

<item 54>
Kunwak River
The Kunwak River is a river of Nunavut, Canada. It flows northeast out of Tulemalu Lake and enters Tebesjuak Lake, Mallery Lake and Princess Mary Lake before
turning southeast and flowing into Thirty Mile Lake on the Kazan River.
</item 54>

<item 55>
Little Muncy Creek
Little Muncy Creek is the major tributary of Muncy Creek in Lycoming and Sullivan Counties, Pennsylvania, United States. Via Muncy Creek and the West Branch
Susquehanna River, it is part of the Susquehanna River drainage basin and waters from it flow ultimately into the Chesapeake Bay.
</item 55>

<item 56>
Darling Mills Creek
The Darling Mills Creek, an urban watercourse that is part of the Parramatta River catchment, is located in Greater Western Sydney, New South Wales, Australia.
</item 56>

<item 57>
Wolli Creek
Wolli Creek () is an urban watercourse of the Cooks River catchment located in the southern suburbs of Sydney, in New South Wales, Australia.
</item 57>

<item 58>
Shoalhaven Scheme
The Shoalhaven Scheme is a dual-purpose water supply and hydro-electric power generation scheme located on the South Coast region of New South Wales, Australia.
</item 58>

<item 59>
Paterson River
Paterson River, a perennial river that is part of the Hunter River catchment, is located in the Hunter and Mid North Coast regions of New South Wales,
Australia.
</item 59>

<item 60>
Parramatta River
The Parramatta River is an intermediate tide dominated, drowned valley estuary located in Sydney, New South Wales, Australia. With an average depth of , the
Parramatta River is the main tributary of Sydney Harbour, a branch of Port Jackson. Secondary tributaries include the smaller Lane Cove and Duck rivers.
</item 60>

<item 61>
ABC Riverina
ABC Riverina is an ABC Local Radio station based in Wagga Wagga and broadcasting to the Riverina and Murrumbidgee Irrigation Area regions in New South Wales.
This includes the towns and cities of Griffith, Goulburn, Leeton and Hay.
</item 61>

<item 62>
Tallebudgera Creek Dam
The Tallebudgera Creek Dam, or colloquially Tally Dam, is a decommissioned embankment dam across the upper reaches of the Tallebudgera Creek, located in the
South East region of Queensland, Australia. The initial purpose of the dam from its establishment until its decommissioning during the 1970s was for the supply
of potable water to the Gold Coast region. There is no public access to the dam.
</item 62>

<item 63>
North Gosford, New South Wales
North Gosford is a south-eastern suburb of the Central Coast region of New South Wales, Australia immediately north-east of Gosford's central business district.
It is part of the local government area.
</item 63>

<item 64>
Wallagaraugh River
The Wallagaraugh River is a perennial river of the Genoa River catchment, with its headwaters located in the South Coast region of New South Wales and its lower
reaches located in the East Gippsland region of Victoria, Australia.
</item 64>

<item 65>
Ekulu River
The River Ekulu is a long river and the largest body of water in the city of Enugu in Enugu State, southeastern Nigeria, and it originates in the same city as
well.
</item 65>

<item 66>
Murrah River
Formed by the confluence of the Mumbulla Creek and Dry River, approximately southeast by south of Quaama, the Murrah River flows generally east, before flowing
into Murrah Lagoon and reaching its mouth into the Tasman Sea of the South Pacific Ocean north of Murrah Beach. The length of the course of the river varies
between and .
</item 66>

<item 67>
Jolly Jack Creek
Jolly Jack Creek is a creek located in British Columbia. The creek flows south into Boundary Creek. This creek was named after local prospector Jolly Jack
Thornton who was the second white settler in the district. This creek is also called "Jolly Creek".
</item 67>

<item 68>
Pinch River
The Pinch River, a perennial river of the Snowy River catchment, is located in the Snowy Mountains region of New South Wales, Australia.
</item 68>

<item 69>
Weabonga, New South Wales
Weabonga is a small village on Swamp Oak Creek, about 37 km south west of Walcha, 33 km south-southeast of Limbri, New South Wales, Australia. It is in the
ridges of the Great Dividing Range and is part of the Tamworth Regional Council local government area and Parry County.
</item 69>

<item 70>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 70>

<item 71>
Gungarlin River
The Gungarlin River, a perennial river of the Snowy River catchment, is located in the Snowy Mountains region of New South Wales, Australia.
</item 71>

<item 72>
Kilaben Bay, New South Wales
Kilaben Bay is a suburb of the city of Lake Macquarie in the Hunter Region of New South Wales, Australia. It is named for the bay of the same name that lies to
the south of the suburb. The suburb's western boundary is heavily forested. Kilaben Bay is one of many suburbs that ring Lake Macquarie, Lake Munmorah, and
Tuggerah Lake. Kilaben Bay is part of the West Ward of the City of Lake Macquarie local government area. For telephone call charges, Kilaben Bay is within the
local call zone of the City of Newcastle.
</item 72>

<item 73>
Cup and Saucer Creek
Cup and Saucer Creek, an urban watercourse of the Cooks River catchment, is located in the Canterbury-Bankstown region of Sydney, in New South Wales, Australia.
</item 73>

<item 74>
Tarka River
The Tarka River is a river in the Eastern Cape, South Africa. Along with the Baviaans River, Grootbrak River and Kat River it is a major eastern tributary of
the Great Fish River. The Lake Arthur Dam and the Kommandodrif Dam are located in this river. The latter is included in the Commando Drift Nature Reserve.
</item 74>

<item 75>
List of crossings of the Kiskiminetas River
This is a complete list of bridges and dams that span the Kiskiminetas River from its confluence at the Conemaugh River and Loyalhanna Creek to its mouth at the
Allegheny River.
</item 75>

<item 76>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 76>

<item 77>
Beardy River
Beardy River, a perennial river that is part of the Murray–Darling basin, is located in the New England region of New South Wales, Australia.
</item 77>

<item 78>
Little Muncy Creek
Little Muncy Creek has its source in Davidson Township in Sullivan County, then flows south in Jordan Township in Lycoming County. It then flows west into
Franklin Township and the village of Lairdsville, running parallel to Pennsylvania Route 118 here. Further west it enters Moreland Township and passes the
village of Opp, before entering Muncy Creek Township, where it flows into Muncy Creek just west of the village of Clarkstown. Other streams feeding Little Muncy
Creek include Marsh Run, Beaver Run, Laurel Run, Big Run, German Run, and Little Indian Run.
</item 78>

<item 79>
Lead Run
Lead Run is a tributary of East Branch Fishing Creek in Sullivan County, Pennsylvania. It is approximately long and flows through Davidson Township. Its
watershed has an area of . The stream has a low pH and poor water quality, although that could potentially be remedied. The main rock formations in the area are
the Catskill Formation, the Huntley Mountain Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the
Deep-Wellsboro-Oquaga association, the Norwich association, and the Oquaga association.
</item 79>

<item 80>
Naas River
The Naas River, a perennial stream of the Murrumbidgee catchment within the Murray-Darling basin, is located in the Australian Capital Territory, Australia.
</item 80>

<item 81>
Taemas Bridge
The Taemas Bridge is a two-lane road bridge crossing the Murrumbidgee River in New South Wales, Australia. The bridge crosses on the river just before it enters
Lake Burrinjuck, which has been created by the Burrinjuck Dam. The bridge is a key part of the road between Yass and Wee Jasper, and from there, to Tumut. The
bridge is around 26 kilometres from Yass and 22 kilometres from Wee Jasper. The current bridge was completed in 1931 and is over 200 metres in length.
</item 81>

<item 82>
Raven Creek
Raven Creek is a tributary of Fishing Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Sugarloaf
Township, Benton Township, and Fishing Creek Township. The watershed of the creek has an area of . Numerous bridges, both covered and non-covered, have been
built over the creek. Its main tributary is East Branch Raven Creek.
</item 82>

<item 83>
List of tributaries of Catawissa Creek
Catawissa Creek is a long creek flowing into the Susquehanna River with 26 named tributaries, of which 19 are direct tributaries. The creek flows through
Luzerne, Schuylkill, and Columbia counties in Pennsylvania. The two shortest tributaries are approximately long, while the longest is about in length. The
tributaries include seventeen runs, six creeks, and three hollows (unnamed streams named after named valleys that they flow through). By length, the five
largest tributaries of Catawissa Creek are Little Catawissa Creek, Tomhicken Creek, Scotch Run, Beaver Run, and Messers Run. By watershed area, the five largest
tributaries are Tomhicken Creek, Little Catawissa Creek, Beaver Run, Scotch Run, and Messers Run.
</item 83>

<item 84>
Chinatown, Sydney
Chinatown (Chinese: 雪梨華埠 or 悉尼唐人街) is an urban locality in the southern part of the Sydney central business district, in New South Wales, Australia. It is
located in Haymarket, between Central station and Darling Harbour. It is part of the local government area of the City of Sydney and is Australia's largest
Chinatown.
</item 84>

<item 85>
Deddick River
The Deddick River is a perennial river of the Snowy River catchment, located in the Alpine region of the Australian state of Victoria.
</item 85>

<item 86>
Cabramatta Creek
Cabramatta Creek, an urban watercourse of the Georges River catchment, is located in the south-western region of Sydney, in New South Wales, Australia.
</item 86>

<item 87>
Reconquista River
The Reconquista River (Spanish, Río Reconquista) is a small river in the province of Buenos Aires, Argentina. Together with the Riachuelo, it is one of the most
contaminated watercourses in the country.
</item 87>

<item 88>
Brodribb River
The Brodribb River is a perennial river of the Snowy River catchment, located in the East Gippsland region of the Australian state of Victoria.
</item 88>

<item 89>
Mount Tomah, New South Wales
Mount Tomah is a locality and a mountain that is located in the Blue Mountains region of the state of New South Wales, Australia. The locality is known for the
Blue Mountains Botanic Garden on the Bells Line of Road.
</item 89>

<item 90>
Pambula River
Pambula River rises in timbered highlands near the locality of Lochiel and flows generally east, flowing through Pambula Lake, before reaching its mouth into
the Tasman Sea of the South Pacific Ocean near the locality of Pambula Beach. The river descends over its course.
</item 90>

<item 91>
Wallingat River
Wallingat River, a watercourse of the Mid-Coast Council system, is located in the Mid North Coast district of New South Wales, Australia.
</item 91>

<item 92>
Daggs Falls
The Daggs Falls is a plunge waterfall on Spring Creek that is located in the Darling Downs region of Queensland, Australia.
</item 92>

<item 93>
Swift River (Teslin Lake)
The Swift River is a river that begins in Yukon Territory and flows southwest into British Columbia to its mouth at the east side of Teslin Lake on the Teslin
River system. The river drains the uppermost portion of the Cassiar Mountains and in its lower reaches traverses the Nisutlin Plateau, which lies along the east
side of Teslin Lake north of the mouth of the Jennings River, which is to the south of the Swift.
</item 93>

<item 94>
Theebine railway station
Theebine railway station (formerly Kilkivan Junction) is a closed railway station on the North Coast railway line of Queensland, Australia at Theebine. Slightly
south of the railway station is the junction between the main North Coast line and the Kingaroy branch, which continues into west Queensland. It is also the
junction for the Dickabram line.
</item 94>

<item 95>
Coxs Creek (Belfield, New South Wales)
Coxs Creek, a watercourse of the Cooks River catchment, is located in the Inner West of Sydney, in New South Wales, Australia.
</item 95>

<item 96>
Crooked Run (Catawissa Creek tributary)
Crooked Run is a tributary of Catawissa Creek in Schuylkill County, Pennsylvania, in the United States. It is approximately long and flows through North Union
Township. The watershed of the stream has an area of . The stream is considered to be a High-Quality Coldwater Fishery and Class A Wild Trout Waters. However,
it is impaired by atmospheric deposition. The main rock formations in the stream's watershed are the Mauch Chunk Formation and the Pocono Formation and the main
soils are the Leck Kill soil and the Hazleton soil.
</item 96>

<item 97>
City of Toowoomba
The City of Toowoomba was a local government area in the Darling Downs region of Queensland, Australia, encompassing the centre and inner suburbs of the
regional city of Toowoomba. The City covered an area of , and existed as a local government entity in various forms from 1860 until 2008, when it amalgamated
with several other councils in the surrounding area to form the Toowoomba Region.
</item 97>

<item 98>
Lansdowne River
Lansdowne River, a watercourse of the Manning River catchment, is located in the Mid North Coast district of New South Wales, Australia.
</item 98>

<item 99>
Kootingal, New South Wales
Kootingal is a town in New South Wales, Australia in the Tamworth Regional Council area. It is commonly called a satellite suburb of Tamworth because of its
closeness and the fact that its residents use Tamworth's services. Founded as an Aboriginal mission, Kootingal traces its name roots to the local Aboriginal
Kamilaroi language. At the 2016 census, Kootingal had a population of 2,126 people.
</item 99>

<item 100>
Barcoongere River
Barcoongere River, a watercourse of the Wooli Wooli River catchment, is located in the Northern Rivers region of New South Wales, Australia.
</item 100>
=== END ITEM id=5cb35deb581b1a55 ===

=== ITEM id=56741156eb76cc3e ===
Gold sentences and facts:
Sentence 0: Western Catalan comprises the two dialects of Northwestern Catalan and Valencian; the Eastern block comprises four dialects: Central Catalan, Balearic, Rossellonese, and Alguerese. Each dialect can be further subdivided in several subdialects.
  Fact 0.0: Western Catalan comprises two dialects: Northwestern Catalan and Valencian.
  Fact 0.1: The Eastern block comprises four dialects.
  Fact 0.2: The four Eastern block dialects are Central Catalan, Balearic, Rossellonese, and Alguerese.
  Fact 0.3: Each dialect can be further subdivided into several subdialects.
Sentence 1: In Majorcan, unstressed vowels reduce to four: /a e ɛ/ follow the Eastern Catalan reduction pattern; however /o ɔ/ reduce to [o], with /u/ remaining distinct, as in Western Catalan.
  Fact 1.0: In Majorcan, unstressed vowels reduce to four.
  Fact 1.1: In Majorcan, the vowels /a e ɛ/ follow the Eastern Catalan reduction pattern.
  Fact 1.2: In Majorcan, the vowels /o ɔ/ reduce to [o].
  Fact 1.3: In Majorcan, the vowel /u/ remains distinct.
  Fact 1.4: The distinct /u/ in Majorcan is as in Western Catalan.

Retrieved items:
<item 1>
Catalan language
Catalan shares many traits with its neighboring Romance languages. However, despite being mostly situated in the Iberian Peninsula, Catalan differs more from
Iberian Romance (such as Spanish and Portuguese) in terms of vocabulary, pronunciation, and grammar than from Gallo-Romance (Occitan, French, Gallo-Italic
languages, etc.). These similarities are most notable with Occitan.
</item 1>

<item 2>
Crown of Aragon
Crown of Aragon Corona d'Aragón (Aragonese) Corona d'Aragó (Catalan) Corona Aragonum (Latin) Corona de Aragón (Spanish) Aragoiko koroa (Basque) Composite
monarchy, confederation of kingdoms, or individual polities ruled by one king 1162 -- 1716 Standard Coat of arms Territories subject to the Crown of Aragon in
1441 Capital see Capital below Languages Official languages: Aragonese, Catalan, Latin Minority languages: Occitan, Sardinian, Corsican, Neapolitan, Sicilian,
Castilian, Basque, Greek, Maltese, Andalusian Arabic, Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism,
</item 2>

<item 3>
Dialect
The Low German varieties spoken in Germany are often counted among the German dialects. This reflects the modern situation where they are roofed by standard
German. This is different from the situation in the Middle Ages when Low German had strong tendencies towards an ausbau language.
</item 3>

<item 4>
Catalan language
Catalan has inherited the typical vowel system of Vulgar Latin, with seven stressed phonemes: /a ɛ e i ɔ o u/, a common feature in Western Romance, except
Spanish. Balearic has also instances of stressed /ə/. Dialects differ in the different degrees of vowel reduction, and the incidence of the pair /ɛ e/.
</item 4>

<item 5>
Catalan language
The morphology of Catalan personal pronouns is complex, specially in unstressed forms, which are numerous (13 distinct forms, compared to 11 in Spanish or 9 in
Italian).  Features include the gender-neutral ho and the great degree of freedom when combining different unstressed pronouns (65 combinations).
</item 5>

<item 6>
Dialect
The Sardinian language is considered to be its own Romance language family, separate not only from standard Italian but also the wider Italo-Dalmatian family,
and it includes the Campidanese Sardinian and Logudorese Sardinian variants. However, Gallurese, Sassarese, and Corsican are also spoken in Sardinia, and these
languages are considered closely related or derived from the Italian Tuscan language and thus are Italo-Dalmatian languages. Furthermore, the Gallo-Romance
language of Ligurian and the Catalan Algherese dialect are also spoken in Sardinia.
</item 6>

<item 7>
Catalan language
Catalan (/ˈkætəlæn/; autonym: català [kətəˈla] or [kataˈla]) is a Romance language named for its origins in Catalonia, in what is northeastern Spain and
adjoining parts of France. It is the national and only official language of Andorra, and a co-official language of the Spanish autonomous communities of
Catalonia, the Balearic Islands, and Valencia (where the language is known as Valencian, and there exist regional standards). It also has semi-official status
in the city of Alghero on the Italian island of Sardinia. It is also spoken with no official recognition in parts of the Spanish autonomous communities of
Aragon (La Franja) and Murcia (Carche), and in the historic French region of Roussillon/Northern Catalonia, roughly equivalent to the department of
Pyrénées-Orientales.
</item 7>

<item 8>
Catalan language
The ascription of Catalan to the Occitano-Romance branch of Gallo-Romance languages is not shared by all linguists and philologists, particularly among Spanish
ones, such as Ramón Menéndez Pidal.
</item 8>

<item 9>
Dialect
The classification of speech varieties as dialects or languages and their relationship to other varieties of speech can be controversial and the verdicts
inconsistent. English and Serbo-Croatian illustrate the point. English and Serbo-Croatian each have two major variants (British and American English, and
Serbian and Croatian, respectively), along with numerous other varieties. For political reasons, analyzing these varieties as "languages" or "dialects" yields
inconsistent results: British and American English, spoken by close political and military allies, are almost universally regarded as dialects of a single
language, whereas the standard languages of Serbia and Croatia, which differ from each other to a similar extent as the dialects of English, are being treated
by some linguists from the region as distinct languages, largely because the two countries oscillate from being brotherly to being bitter enemies. (The
Serbo-Croatian language article deals with this topic much more fully.)
</item 9>

<item 10>
Serbo-Croatian
Like most Slavic languages, there are mostly three genders for nouns: masculine, feminine, and neuter, a distinction which is still present even in the plural
(unlike Russian and, in part, the Čakavian dialect). They also have two numbers: singular and plural. However, some consider there to be three numbers (paucal
or dual, too), since (still preserved in closely related Slovene) after two (dva, dvije/dve), three (tri) and four (četiri), and all numbers ending in them
(e.g. twenty-two, ninety-three, one hundred four) the genitive singular is used, and after all other numbers five (pet) and up, the genitive plural is used.
(The number one [jedan] is treated as an adjective.) Adjectives are placed in front of the noun they modify and must agree in both case and number with it.
</item 10>

<item 11>
Catalan language
In Central Catalan, unstressed vowels reduce to three: /a e ɛ/ > [ə]; /o ɔ u/ > [u]; /i/ remains distinct. The other dialects have different vowel reduction
processes (see the section pronunciation of dialects in this article).
</item 11>

<item 12>
Catalan language
Despite its relative lexical unity, the two dialectal blocks of Catalan (Eastern and Western) show some differences in word choices. Any lexical divergence
within any of the two groups can be explained as an archaism. Also, usually Central Catalan acts as an innovative element.
</item 12>

<item 13>
Catalan language
Western Catalan comprises the two dialects of Northwestern Catalan and Valencian; the Eastern block comprises four dialects: Central Catalan, Balearic,
Rossellonese, and Alguerese. Each dialect can be further subdivided in several subdialects.
</item 13>

<item 14>
Dialect
The extent to which the dialects are spoken varies according to a number of factors: In Northern Germany, dialects are less common than in the South. In cities,
dialects are less common than on the countryside. In a public environment, dialects are less common than in a familiar environment.
</item 14>

<item 15>
Catalan language
In Majorcan, unstressed vowels reduce to four: /a e ɛ/ follow the Eastern Catalan reduction pattern; however /o ɔ/ reduce to [o], with /u/ remaining distinct,
as in Western Catalan.
</item 15>

<item 16>
Catalan language
The dialects of the Catalan language feature a relative uniformity, especially when compared to other Romance languages; both in terms of vocabulary, semantics,
syntax, morphology, and phonology. Mutual intelligibility between dialects is very high, estimates ranging from 90% to 95%. The only exception is the isolated
idiosyncratic Alguerese dialect.
</item 16>

<item 17>
Catalan language
Valencian is classified as a Western dialect, along with the northwestern varieties spoken in Western Catalonia (provinces of Lleida and the western half of
Tarragona). The various forms of Catalan and Valencian are mutually intelligible (ranging from 90% to 95%)
</item 17>

<item 18>
Catalan language
In Eastern Catalan (except Majorcan), unstressed vowels reduce to three: /a e ɛ/ > [ə]; /o ɔ u/ > [u]; /i/ remains distinct. There are a few instances of
unreduced [e], [o] in some words. Alguerese has lowered [ə] to [a].
</item 18>

<item 19>
Catalan language
In Western Catalan, unstressed vowels reduce to five: /e ɛ/ > [e]; /o ɔ/ > [o]; /a u i/ remain distinct. This reduction pattern, inherited from Proto-Romance,
is also found in Italian and Portuguese. Some Western dialects present further reduction or vowel harmony in some cases.
</item 19>

<item 20>
Estonian language
The Estonian dialects are divided into two groups – the northern and southern dialects, historically associated with the cities of Tallinn in the north and
Tartu in the south, in addition to a distinct kirderanniku dialect, that of the northeastern coast of Estonia.
</item 20>
=== END ITEM id=56741156eb76cc3e ===
