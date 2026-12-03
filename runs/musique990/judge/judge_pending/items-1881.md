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

=== ITEM id=94cac9011d8072e4 ===
Gold sentences and facts:
Sentence 0: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 0.0: Israel is officially the State of Israel.
  Fact 0.1: Israel is a country in the Middle East.
  Fact 0.2: Israel lies on the southeastern shore of the Mediterranean Sea.
  Fact 0.3: Israel lies on the northern shore of the Red Sea.
  Fact 0.4: Israel has a land border with Lebanon to the north.
  Fact 0.5: Israel has a land border with Syria to the northeast.
  Fact 0.6: Israel has a land border with Jordan on the east.
  Fact 0.7: Israel has land borders with the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 0.8: Israel has a land border with Egypt to the southwest.
  Fact 0.9: Israel contains geographically diverse features within its relatively small area.
  Fact 0.10: Israel's economy and technology center is Tel Aviv.
  Fact 0.11: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 0.12: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 0.13: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 0.14: In 2017, 74.7% of Israel's population was Jewish.
  Fact 0.15: In 2017, 20.8% of Israel's population was Arab.
  Fact 0.16: In 2017, 4.5% of Israel's population was other groups.
Sentence 1: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 1.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 1.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 1.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 1.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 1.4: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 1.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 1.6: Most of Saudi Arabia's boundaries with the UAE, Oman, and the Republic of Yemen are undefined.
  Fact 1.7: Because those boundaries are undefined, the exact size of Saudi Arabia remains unknown.
  Fact 1.8: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 1.9: The Saudi government estimate of the country's area is 2,217,949 square kilometres.
  Fact 1.10: Other reputable estimates of Saudi Arabia's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 1.11: Less than 1% of Saudi Arabia's total area is suitable for cultivation.
  Fact 1.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 2: Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
  Fact 2.0: Kharg Island is a continental island in the Persian Gulf belonging to Iran.
  Fact 2.1: Kharg Island is located off the coast of Iran.
  Fact 2.2: Kharg Island is northwest of the Strait of Hormuz.
  Fact 2.3: Kharg Island is administered by the adjacent coastal Bushehr Province.
  Fact 2.4: Kharg Island provides a sea port for the export of oil.
  Fact 2.5: Kharg Island extends Iranian territorial sea claims into the Persian Gulf oil fields.
  Fact 2.6: Kharg, the only city in the Kharg District, is located on Kharg Island.
Sentence 3: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 3.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 3.1: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 3.2: Ibn Saud united the four regions into a single state through a series of conquests.
  Fact 3.3: Ibn Saud's conquests began in 1902 with the capture of Riyadh.
  Fact 3.4: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 3.5: Saudi Arabia has since been an absolute monarchy.
  Fact 3.6: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 3.7: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 3.8: The global spread of the Wahhabi movement has been largely financed by the oil and gas trade.
  Fact 3.9: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 3.10: The Two Holy Mosques are Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 3.11: The Two Holy Mosques are the two holiest places in Islam.
  Fact 3.12: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 3.13: As of 2013, 20 million of Saudi Arabia's population were Saudi nationals.
  Fact 3.14: As of 2013, 8 million of Saudi Arabia's population were foreigners.
  Fact 3.15: As of 2017, Saudi Arabia's population is 33 million.
  Fact 3.16: The state's official language is Arabic.

Retrieved items:
<item 1>
Gazit
Gazit () is a kibbutz in northern Israel. Located in the Galilee, it falls under the jurisdiction of Jezreel Valley Regional Council. In it had a population of
.
</item 1>

<item 2>
Dyas Island
Whisler Island is an uninhabited island within Qikiqtaaluk Region, Nunavut, Canada. An island within an island, it is located in Lake Hazen on Ellesmere Island
within Quttinirpaaq National Park. It lies opposite Wagon Hill.
</item 2>

<item 3>
Pimpirev Glacier
Pimpirev Glacier (Pimpirev Lednik \pim-'pi-rev 'led-nik\) on Livingston Island in the South Shetland Islands, Antarctica is situated south of the glacial divide
between the Drake Passage and Bransfield Strait, southeast of Tundzha Glacier, southwest of Saedinenie Snowfield, west of Perunika Glacier and east-northeast of
Kamchiya Glacier. The feature extends 5.5 km in a southeast-northwest direction, and 1.8 km in northwest-southeast direction. The glacier drains southeastwards
towards Pimpirev Beach, mostly terminating on the shore, and on several occasions penetrating the South Bay waters east-northeast of Ereby Point.
</item 3>

<item 4>
Holluschickie Bay
Holluschickie Bay () is a bay on the west coast of James Ross Island, Antarctica, entered between Matkah Point and Kotick Point. It was probably first seen by
Otto Nordenskiöld in 1903. The bay was surveyed by the Falkland Islands Dependencies Survey (FIDS) in 1945; the name arose during a subsequent visit by a FIDS
party in 1952, when a large number of young seals was observed near the mouth of the bay, after the word used for the young seals in Rudyard Kipling's story
"The White Seal" in "The Jungle Book".
</item 4>

<item 5>
Kharg, Iran
Kharg (; also Romanized as Khārk) is a city in and capital of Kharg District, in Bushehr County, Bushehr Province, Iran. At the 2006 census, its population was
8,196, in 1,963 families. Kharg is located on Kharg Island in the Persian Gulf.
</item 5>

<item 6>
Ngunguru River
The Ngunguru River is a river of the Northland Region of New Zealand's North Island. It initially flows southwest before turning east to flow into a long, wide
estuary which empties into Ngunguru Bay to the northwest of Whangarei. The town of Ngunguru sits on the estuary's north bank at its opening to the bay.
</item 6>

<item 7>
Gamal Abdel Nasser
Simultaneous with Israel's February raid, the Baghdad Pact was formed between some regional allies of the UK. Nasser considered the Baghdad Pact a threat to his
efforts to eliminate British military influence in the Middle East, and a mechanism to undermine the Arab League and "perpetuate [Arab] subservience to Zionism
and [Western] imperialism". Nasser felt that if he was to maintain Egypt's regional leadership position he needed to acquire modern weaponry to arm his
military. When it became apparent to him that Western countries would not supply Egypt under acceptable financial and military terms, Nasser turned to the
Eastern Bloc and concluded a US$320,000,000 armaments agreement with Czechoslovakia on 27 September. Through the Czechoslovakian arms deal, the balance of power
between Egypt and Israel was more or less equalized and Nasser's role as the Arab leader defying the West was enhanced.
</item 7>

<item 8>
Inverleith Harbour
Inverleith Harbour is a small bay between Andrews Point and Briggs Peninsula along the northeast coast of Anvers Island, in the Palmer Archipelago, Antarctica.
It was presumably discovered by whalers working in this area who gave the name "Inverleith" or "Leith Harbour". "Inverleith Harbour" ("inver" meaning the place
of meeting of rivers or where a river falls into the sea or lake) is recommended because the name "Leith Harbour" is used elsewhere in the Antarctic. Leith,
Scotland, is the home of Salvesen and Company, a whaling firm which has operated extensively in Antarctic waters.
</item 8>

<item 9>
Thousand Islands National Park
Thousand Islands National Park (established 1904), formerly known as the St. Lawrence Islands National Park, is located on the 1000 Islands Parkway in the
Thousand Islands Region of the Saint Lawrence River. The islands are actually the worn-down tops of ancient mountains. This region, the Frontenac Axis, connects
the Canadian Shield from Algonquin Park in Ontario to the Adirondack Mountains in New York.
</item 9>

<item 10>
District of Ungava
The District of Ungava was a regional administrative district of Canada's Northwest Territories from 1895 to 1920, although it effectively ceased operation in
1912. It covered the northern portion of what is today Quebec, the interior of Labrador, and the offshore islands to the west and north of Quebec, which are now
part of Nunavut.
</item 10>

<item 11>
Schmidt Island
Schmidt Island () is one of the islands of the Severnaya Zemlya group in the Russian Arctic and was named after Soviet scientist and first head of the Chief
Directorate of the Northern Sea Route, Otto Schmidt. It is located at the far northwestern end of the archipelago and lies slightly south of the Arctic Cape on
Komsomolets Island.
</item 11>

<item 12>
National parks and nature reserves of Israel
National parks of Israel are declared historic sites or nature reserves, which are mostly operated and maintained by the National Nature and Parks Authority. As
of 2015, Israel maintains more than 400 nature reserves that protect 2,500 species of indigenous wild plants, 20 species of fish, 400 species of birds and 70
species of mammals.
</item 12>

<item 13>
Isles of Scilly
The population of all the islands at the 2011 census was 2,203. Scilly forms part of the ceremonial county of Cornwall, and some services are combined with
those of Cornwall. However, since 1890, the islands have had a separate local authority. Since the passing of the Isles of Scilly Order 1930, this authority has
had the status of a county council and today is known as the Council of the Isles of Scilly.
</item 13>

<item 14>
Route 888 (Israel)
Route 888 is a north-south regional highway in northern Israel. It begins at Beit Tzida junction with Highway 87 and ends at Beit HaMekhes junction with Highway
91.
</item 14>

<item 15>
Adélie Land
Adélie Land ("French: Terre Adélie") is a claimed territory on the continent of Antarctica. It stretches from a coastline area along the Great Southern Ocean
inland all the way to the South Pole. France administrates it as one of five districts of the French Southern and Antarctic Lands since 1955 and apply the
Antarctic Treaty System rules since 1961. Article 4 deals with territorial claims, and although it does not renounce or diminish any preexisting claims to
sovereignty, it also does not prejudice the position of Contracting Parties in their recognition or non-recognition of territorial sovereignty. France has had a
permanent station in Adélie Land since April 9, 1950. The current Dumont d'Urville Station has a winter population around 33, but this goes up to about 78
during the Antarctic summer.
</item 15>

<item 16>
Partridge Lake (BC-Yukon)
Partridge Lake is a lake in the Yukon and British Columbia, Canada that is part of the Bering Sea drainage basin. The primary inflow, at the south, and outflow,
at the north, is the Partridge River, which flows via Bennett Lake, the Nares River, Tagish Lake, the Tagish River and the Yukon River to the Bering Sea. A
secondary inflow, at the southwest, is Jones Creek.
</item 16>

<item 17>
Israel
On 11 March 1978, a PLO guerilla raid from Lebanon led to the Coastal Road Massacre. Israel responded by launching an invasion of southern Lebanon to destroy
the PLO bases south of the Litani River. Most PLO fighters withdrew, but Israel was able to secure southern Lebanon until a UN force and the Lebanese army could
take over. The PLO soon resumed its policy of attacks against Israel. In the next few years, the PLO infiltrated the south and kept up a sporadic shelling
across the border. Israel carried out numerous retaliatory attacks by air and on the ground.
</item 17>

<item 18>
Traub Glacier
Traub Glacier is a glacier on Greenwich Island in the South Shetland Islands, Antarctica extending 2.5 km in northwest-southeast direction and 4 km in
southwest-northeast direction and draining the east slopes of Dryanovo Heights to flow eastwards into Discovery Bay.
</item 18>

<item 19>
Striation Valley
Striation Valley is a valley trending south-east towards George VI Sound, lying immediately north of Jupiter Glacier, near the east coast of Alexander Island,
Antarctica. The valley was first surveyed by a field party from the Department of Geography at the University of Aberdeen, with British Antarctic Survey
support, in 1978-79. The name derives from glacial striations found on rocks in the valley. The site lies within Antarctic Specially Protected Area (ASPA)
No.147.
</item 19>

<item 20>
Kakisa Lake
Kakisa Lake is a large lake located in the Northwest Territories, Canada. It is fed by the Kakisa River, and near to the community of Kakisa. An outcropping of
the Kakisa Formation occurs along the side of this lake.
</item 20>

<item 21>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 21>

<item 22>
Smith Island, Maryland
Smith Island is an island on the Chesapeake Bay, on the border of Maryland and Virginia territorial waters in the United States.
</item 22>

<item 23>
Fish Islands
The Fish Islands () are a group of small islands lying in the northern part of the entrance to Holtedahl Bay, off the west coast of Graham Land, Antarctica.
They were discovered and named by the British Graham Land Expedition, 1934–37, under John Rymill.
</item 23>

<item 24>
Kingdom of Iceland
On 1 December 1918, the Act of Union, an agreement with Denmark, recognized Iceland as a fully sovereign state, an independent country in personal union with
Denmark through a common monarch. The Kingdom of Iceland established its own flag and coat of arms and asked that Denmark represent its foreign affairs and
defence interests on its behalf while retaining full control over its foreign affairs and defence. Iceland opened its first Embassy in 1920. The Act would be
reviewed in 1940 and could be revoked three years later if agreement to continue it could not be reached.
</item 24>

<item 25>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 25>

<item 26>
Eritrea
Eritrea (/ ˌɛrɪˈtreɪ. ə / or / ˌɛrɪˈtriːə /; Tigrinya: ኤርትራ, listen (help info)), officially the State of Eritrea, is a country in the Horn of Africa, with its
capital at Asmara. It is bordered by Sudan in the west, Ethiopia in the south, and Djibouti in the southeast. The northeastern and eastern parts of Eritrea have
an extensive coastline along the Red Sea. The nation has a total area of approximately 117,600 km (45,406 sq mi), and includes the Dahlak Archipelago and
several of the Hanish Islands. Its toponym Eritrea is based on the Greek name for the Red Sea (Ἐρυθρὰ Θάλασσα Erythra Thalassa), which was first adopted for
Italian Eritrea in 1890.
</item 26>

<item 27>
Scott Island (Nunavut)
Scott Island is an uninhabited island in the Qikiqtaaluk Region of Nunavut, Canada. It is located in Baffin Bay, off the eastern coast of Baffin Island, in the
middle of Scott Inlet, north of the confluence of Clark Fiord and Gibbs Fiord which embrace Sillem Island.
</item 27>

<item 28>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 28>

<item 29>
Dornbusch (Hiddensee)
The Dornbusch is a region of low rolling hills in the northern part of the German Baltic Sea island of Hiddensee. It consists mainly of ice age depositions,
that were left behind after the glacier thawed. It is one of three island cores of the Hiddensee responsible for the emergence of the lowland.
</item 29>

<item 30>
Dead Horse Bay
Dead Horse Bay is a small water body off Barren Island, between the Gerritsen Inlet and Rockaway Inlet in the New York City borough of Brooklyn.
</item 30>

<item 31>
Northwest Passage
For centuries, European explorers sought a navigable passage as a possible trade route to Asia. An ice - bound northern route was discovered in 1850 by the
Irish explorer Robert McClure; it was through a more southerly opening in an area explored by the Scotsman John Rae in 1854 that Norwegian Roald Amundsen made
the first complete passage in 1903 -- 1906. Until 2009, the Arctic pack ice prevented regular marine shipping throughout most of the year. Arctic sea ice
decline has rendered the waterways more navigable for ice navigation.
</item 31>

<item 32>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 32>

<item 33>
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 33>

<item 34>
Georgian Bay
Georgian Bay (French: Baie Georgienne) is a large bay of Lake Huron, located entirely within Ontario, Canada. The main body of the bay lies east of the Bruce
Peninsula and Manitoulin Island. To its northwest is the North Channel.
</item 34>

<item 35>
Iran
Iran (/aɪˈræn/ or i/ɪˈrɑːn/; Persian: Irān – ایران‎‎ [ʔiːˈɾɒːn] ( listen)), also known as Persia (/ˈpɜːrʒə/ or /ˈpɜːrʃə/), officially the Islamic Republic of
Iran (جمهوری اسلامی ایران – Jomhuri ye Eslāmi ye Irān [d͡ʒomhuːˌɾije eslɒːˌmije ʔiːˈɾɒːn]), is a sovereign state in Western Asia. It is bordered to the
northwest by Armenia, the de facto Nagorno-Karabakh Republic, and Azerbaijan; to the north by Kazakhstan and Russia across the Caspian Sea; to the northeast by
Turkmenistan; to the east by Afghanistan and Pakistan; to the south by the Persian Gulf and the Gulf of Oman; and to the west by Turkey and Iraq.
</item 35>

<item 36>
Joinville Island group
Joinville Island group is a group of antarctic islands, lying off the northeastern tip of the Antarctic Peninsula, from which Joinville Island group is
separated by the Antarctic Sound. Joinville Island, located at , is the largest island of the Joinville Island group. Immediately north of Joinville Island and
separated by Larsen Channel lies D'Urville Island, Antarctica, the northernmost island of the Joinville Island group, being located at .
</item 36>

<item 37>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 37>

<item 38>
Clerke Rocks
The Clerke Rocks are a group of small rocky islands some southeast of South Georgia that extend from east to west. The Clerke Rocks include The Office Boys ()
at the northeastern end and Nobby (Spanish: "Islote Llamativo" or "Roca Notable") at the southeastern end of the group. The islands belong to the British
Overseas Territory of South Georgia and the South Sandwich Islands and are also claimed by Argentina as part of Tierra del Fuego Province.
</item 38>

<item 39>
Hoek Glacier
Hoek Glacier () is a glacier flowing into Dimitrov Cove northeast of Veshka Point on the northwest coast of Velingrad Peninsula on Graham Coast in Graham Land,
Antarctica, southward of the Llanquihue Islands. It was charted by the British Graham Land Expedition under John Rymill, 1934–37, and was named by the UK
Antarctic Place-Names Committee in 1959 for Henry W. Hoek (1878–1951), a pioneer Swiss (formerly German) ski-mountaineer and author of one of the earliest
skiing manuals.
</item 39>

<item 40>
The World (archipelago)
The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a
world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from
Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was
originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist
companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
</item 40>

<item 41>
Chagar Bazar
Chagar Bazar is located in Al-Hasakah Governorate, approximately north of Al-Hasakah, on the Wadi Dara, a tributary to the Khabur River. The ancient site
measures approximately .
</item 41>

<item 42>
Bering Sea
The Bering Sea is separated from the Gulf of Alaska by the Alaska Peninsula. It covers over and is bordered on the east and northeast by Alaska, on the west by
Russian Far East and the Kamchatka Peninsula, on the south by the Alaska Peninsula and the Aleutian Islands and on the far north by the Bering Strait, which
connects the Bering Sea to the Arctic Ocean's Chukchi Sea. Bristol Bay is the portion of the Bering Sea which separates the Alaska Peninsula from mainland
Alaska. The Bering Sea is named for Vitus Bering, a Danish navigator in Russian service, who in 1728 was the first European to systematically explore it,
sailing from the Pacific Ocean northward to the Arctic Ocean.
</item 42>

<item 43>
Israel
Israel operates under a parliamentary system as a democratic republic with universal suffrage. A member of parliament supported by a parliamentary majority
becomes the prime minister—usually this is the chair of the largest party. The prime minister is the head of government and head of the cabinet. Israel is
governed by a 120-member parliament, known as the Knesset. Membership of the Knesset is based on proportional representation of political parties, with a 3.25%
electoral threshold, which in practice has resulted in coalition governments.
</item 43>

<item 44>
Manitung Island
Manitung Island is an uninhabited island in the Qikiqtaaluk Region of Nunavut, Canada. It is located in Davis Strait, southeast of Baffin Island's Cumberland
Peninsula and north of Auyuittuq National Park Reserve. Other islands in the immediate vicinity include Alikdjuak Island, Kekertaluk Island, Nedlukseak Island,
and Nudlung Island.
</item 44>

<item 45>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 45>

<item 46>
Fuerza Aérea Glacier
Fuerza Aérea Glacier is a glacier on Greenwich Island in the South Shetland Islands, Antarctica, extending in a northeast–southwest direction and in a
southeast–northwest direction and draining the northwest slopes of the Breznik Heights to flow northwestwards into Discovery Bay.
</item 46>

<item 47>
Aegean dispute
Several of the Aegean issues deal with the delimitation of both countries' zones of influence in the air and on the sea around their respective territories.
These issues owe their virulence to a geographical peculiarity of the Aegean sea and its territories. While the mainland coasts of Greece and Turkey bordering
the Aegean Sea on both sides represent roughly equal shares of its total coastline, the overwhelming number of the many Aegean islands belong to Greece. In
particular, there is a chain of Greek islands lined up along the Turkish west coast (Lesbos, Chios, Samos, and the Dodecanese islands), partly in very close
proximity to the mainland. Their existence blocks Turkey from extending any of its zones of influence beyond a few nautical miles off its coastline. As the
breadth of maritime and areal zones of influence, such as the territorial waters and national airspace, are measured from the nearest territory of the state in
question, including its islands, any possible extension of such zones would necessarily benefit Greece much more than Turkey proportionally.
</item 47>

<item 48>
Jidda Island
Jidda Islands () are a group of 3 small uninhabited islets in Bahrain. It lies to the west of Bahrain Island and just north of Umm an Nasan in Persian Gulf.
They lie west of the capital, Manama, on Bahrain Island.
</item 48>

<item 49>
Kaliningrad
Kaliningrad (Russian: Калининград, IPA: (kəljɪnjɪnˈɡrat); former German name: Königsberg; Yiddish: קעניגסבערג, Kenigsberg; Russian: Кёнигсберг, tr. Kyonigsberg;
Old Prussian: Twangste, Kunnegsgarbs, Knigsberg) is the administrative center of Kaliningrad Oblast, a Russian exclave between Poland and Lithuania on the
Baltic Sea.
</item 49>

<item 50>
Kilaben Bay, New South Wales
Kilaben Bay is a suburb of the city of Lake Macquarie in the Hunter Region of New South Wales, Australia. It is named for the bay of the same name that lies to
the south of the suburb. The suburb's western boundary is heavily forested. Kilaben Bay is one of many suburbs that ring Lake Macquarie, Lake Munmorah, and
Tuggerah Lake. Kilaben Bay is part of the West Ward of the City of Lake Macquarie local government area. For telephone call charges, Kilaben Bay is within the
local call zone of the City of Newcastle.
</item 50>

<item 51>
Matthews Island
Matthews Island is the largest of the Robertson Islands in the South Orkney Islands off Antarctica. It lies immediately south-east of Coronation Island, from
which it is separated by a narrow channel known as the Divide. Matthews Island was mapped as part of Coronation Island until January 1957 when a Falkland
Islands Dependencies Survey (FIDS) party established its insularity. It was named by the UK Antarctic Place-Names Committee in 1959 for Drummond H. Matthews, a
FIDS geologist at Signy Island in 1956.
</item 51>

<item 52>
Charlton Island
Charlton Island is an uninhabited island located in James Bay, Qikiqtaaluk Region, Nunavut, Canada. Located northwest of Rupert Bay, it has an area of .
</item 52>

<item 53>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 53>

<item 54>
Klehini River
The Klehini River is about long from its source in British Columbia to its mouth at the Chilkat River, of which it is the largest tributary. The Klehini River
is renowned for its salmon runs, its biannual congregation of bald eagles—the second largest in the Haines area after the Chilkat River's Council Grounds—and
for the Klehini Falls. The Klehini also delineates the northern boundary of the Chilkat Range.
</item 54>

<item 55>
Hargrave River (Nunavut)
The Hargrave River is a river in the Arctic Ocean drainage basin in Kitikmeot Region, Nunavut, Canada. It is on the Kent Peninsula, and has its mouth on Dease
Strait.
</item 55>

<item 56>
Thomson Islet
Thomson Islet is an island a few hundred ms east of Tern Cliffs and the Jardine River Resource Reserve Jardine River National Park in the Great Barrier Reef
Marine Park Queensland, Australia, in the Cape York Peninsula about southeast of Bamaga.
</item 56>

<item 57>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 57>

<item 58>
1948 Arab–Israeli War
On 15 May 1948, the ongoing civil war transformed into an inter-state conflict between Israel and the Arab states, following the Israeli Declaration of
Independence the previous day. A combined invasion by Egypt, Jordan and Syria, together with expeditionary forces from Iraq, entered Palestine -- Jordan having
declared privately to Yishuv emissaries on 2 May that it would abide by a decision not to attack the Jewish state. The invading forces took control of the Arab
areas and immediately attacked Israeli forces and several Jewish settlements. The 10 months of fighting, interrupted by several truce periods, took place mostly
on the former territory of the British Mandate and for a short time also in the Sinai Peninsula and southern Lebanon.
</item 58>

<item 59>
Dorset Island
Dorset Island or Cape Dorset Island is one of the Canadian Arctic islands located in Hudson Strait, Nunavut, Canada. It lies off the Foxe Peninsula area of
southwestern Baffin Island in the Qikiqtaaluk Region. It is serviced by an airport and a harbour.
</item 59>

<item 60>
Haifa District
Haifa District (, "Mehoz Ḥeifa"; ) is an administrative district surrounding the city of Haifa, Israel. The district is one of seven administrative districts of
Israel, and its capital is Haifa. The district land area is 864 km (299.3 mi).
</item 60>

<item 61>
Israel
Israel has two official languages, Hebrew and Arabic. Hebrew is the primary language of the state and is spoken everyday by the majority of the population, and
Arabic is spoken by the Arab minority and Hebrew is taught in Arab schools. English was an official language during the Mandate period; it lost this status
after the creation of Israel, but retains a role comparable to that of an official language, as may be seen in road signs and official documents. Many Israelis
communicate reasonably well in English, as many television programs are broadcast in English with subtitles and the language is taught from the early grades in
elementary school. In addition, Israeli universities offer courses in the English language on various subjects. As a country of immigrants, many languages can
be heard on the streets. Due to mass immigration from the former Soviet Union and Ethiopia (some 130,000 Ethiopian Jews live in Israel), Russian and Amharic are
widely spoken. More than one million Russian-speaking immigrants arrived in Israel from the former Soviet Union states between 1990 and 2004. French is spoken
by around 700,000 Israelis, mostly originating from France and North Africa (see Maghrebi Jews).
</item 61>

<item 62>
Troll Airfield
Troll Airfield is an airstrip located from the research station Troll in Princess Martha Coast in Queen Maud Land, Antarctica. Owned and operated by the
Norwegian Polar Institute, it consists of a runway on glacial blue ice on the Antarctic ice sheet. The airport is located at above mean sea level and is from
the coast.
</item 62>

<item 63>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 63>

<item 64>
Isle of Normandy
Isle of Normandy or Normandy Island or Normandy Isles or Normandy Isle is a neighborhood of North Beach in the city of Miami Beach, Florida, United States. It
is located along the eastern shore of Biscayne Bay.
</item 64>

<item 65>
Geography of Saudi Arabia
The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen.
Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The
kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly
two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size
of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and
2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the
towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
</item 65>

<item 66>
Landing Cove
Landing Cove () is a cove north of Conroy Point on the northwest side of Moe Island in the South Orkney Islands, Antarctica. It was so named by the UK Antarctic
Place-Names Committee because the cove provides the only possible landing place for small boats on the island.
</item 66>

<item 67>
Territorial waters
Territorial waters or a territorial sea, as defined by the 1982 United Nations Convention on the Law of the Sea, is a belt of coastal waters extending at most
12 nautical miles (22.2 km; 13.8 mi) from the baseline (usually the mean low - water mark) of a coastal state. The territorial sea is regarded as the sovereign
territory of the state, although foreign ships (civilian) are allowed innocent passage through it, or transit passage for straits; this sovereignty also extends
to the airspace over and seabed below. Adjustment of these boundaries is called, in international law, maritime delimitation.
</item 67>

<item 68>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 68>

<item 69>
Chott Melrhir
Chott Melrhir () also known as Chott Melghir or Chott Melhir is an endorheic salt lake in northeastern Algeria. It the westernmost part of a series of
depressions, which extend from the Gulf of Gabès into the Sahara. They were created between Miocene and Early Pleistocene as a result of compression
accompanying the formation of the Atlas Mountains. With the maximum area of about , Chott Melrhir is the largest lake in Algeria. It lies almost entirely below
the sea level and contains the lowest point in Algeria, . Its size varies over the year and is usually larger than from east to west. The nearby cities are
Biskra (60 km north-east), El Oued and Touggourt (85 km south).
</item 69>

<item 70>
Bravo Glacier
Bravo Glacier is a glacier on Greenwich Island in the South Shetland Islands, Antarctica extending 2.1 km in northwest-southeast direction and 2.3 km in
southwest-northeast direction and draining the south slopes of Dryanovo Heights to flow southeastwards into Shopski Cove.
</item 70>

<item 71>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 71>

<item 72>
Ami'oz
Ami'oz () is a moshav in southern Israel. Located in the Hevel Eshkol area of the north-western Negev desert near the border with the Gaza Strip, it falls under
the jurisdiction of Eshkol Regional Council. In it had a population of .
</item 72>

<item 73>
Northwest Territories
Located in northern Canada, the territory borders Canada's two other territories, Yukon to the west and Nunavut to the east, as well as three provinces: British
Columbia to the southwest, and Alberta and Saskatchewan to the south. It possibly meets Manitoba at a quadripoint to the extreme southeast, though surveys have
not been completed. It has a land area of 1,183,085 km2 (456,792 sq mi).Geographical features include Great Bear Lake, the largest lake entirely within Canada,
and Great Slave Lake, the deepest body of water in North America at 614 m (2,014 ft), as well as the Mackenzie River and the canyons of the Nahanni National
Park Reserve, a national park and UNESCO World Heritage Site. Territorial islands in the Canadian Arctic Archipelago include Banks Island, Borden Island, Prince
Patrick Island, and parts of Victoria Island and Melville Island. Its highest point is Mount Nirvana near the border with Yukon at an elevation of 2,773 m
(9,098 ft).
</item 73>

<item 74>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 74>

<item 75>
Sea of Sardinia
The Sea of Sardinia is a body of water in the Mediterranean Sea between the Spanish archipelago of Balearic Islands and the Italian island of Sardinia.
</item 75>

<item 76>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 76>

<item 77>
Wollaston Peninsula
The Wollaston Peninsula (previously, Wollaston Land) is a west-pointing peninsula located on southwestern Victoria Island, Canada. It is bordered by Prince
Albert Sound to the north, Amundsen Gulf to the west and Dolphin and Union Strait to the south. Most of the peninsula lies in Nunavut's Kitikmeot Region but a
smaller portion lies within the Northwest Territories's Inuvik Region. The peninsula is long, and between wide. Its westernmost point is Cape Baring.
</item 77>

<item 78>
Israel
The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
</item 78>

<item 79>
Harmony Point
Harmony Point is a point which lies close west of Harmony Cove and forms the western extremity of Nelson Island, in the South Shetland Islands of Antarctica. It
was charted in 1935 by Discovery Investigations personnel on the "Discovery II", and named from association with Harmony Cove.
</item 79>

<item 80>
Solis Glacier
Solis Glacier is a glacier on Greenwich Island in the South Shetland Islands, Antarctica extending 2.8 km in southeast-northwest direction and 1.8 km in
southwest-northeast direction and draining the north slopes of Breznik Heights to flow northwestwards into Yankee Harbour.
</item 80>

<item 81>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 81>

<item 82>
Upper Klamath Lake
Upper Klamath Lake (sometimes called Klamath Lake) (Klamath:? ews, ``lake '') is a large, shallow freshwater lake east of the Cascade Range in south - central
Oregon in the United States. The largest body of fresh water by surface area in Oregon, it is approximately 25 miles (40 km) long and 8 miles (13 km) wide and
extends northwest from the city of Klamath Falls. It sits at an average elevation of 4,140 feet (1,260 m).
</item 82>

<item 83>
Karakum Desert
The desert is crossed by the second largest irrigation canal in the world, the Karakum Canal, which brings water from the Amu Darya to southern regions of the
desert. Construction on the canal was started in 1954 and completed in 1958. It is 1,375 km in length, and carries 13-20 km³ of water annually. Leakages from
the canal have created lakes and ponds along the canal and the rise in groundwater has caused widespread soil salination.
</item 83>

<item 84>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 84>

<item 85>
Clearwater River (Quebec)
The Clearwater River (in French: Rivière à l'Eau Claire) is a river flowing on the east shore of Lake Guillaume-Delisle (formerly designated "Richmond Gulf"),
which empties into the Hudson Bay. The "Clearwater River" is located in Nunavik, in the west of the Labrador peninsula, in the administrative region of
Nord-du-Québec, in Quebec, in Canada. This river drains Clearwater Lake into Lac Guillaume-Delisle.
</item 85>

<item 86>
Geography of Pakistan
Pakistan is bordered by India to the east, Afghanistan to the west and Iran to the southwest while China borders the country in the northeast. The nation is
geopolitically placed within some of the most controversial regional boundaries which share disputes and have many - a-times escalated military tensions between
the nations, e.g., that of Kashmir with India and the Durand Line with Afghanistan. Its western borders include the Khyber Pass and Bolan Pass that have served
as traditional migration routes between Central Eurasia and South Asia.
</item 86>

<item 87>
Duncan Islands
The Duncan Islands are a group of islands in the Torres Strait Islands archipelago, located northwest of the Bramble Channel of Torres Strait in Queensland,
Australia. The islands are situated north of Thursday Island and approximately southwest of Badu Island. The Duncan Islands are located within the Torres Strait
Island Region local government area.
</item 87>

<item 88>
Israel
Since the existence of the earliest Jewish diaspora, many Jews have aspired to return to "Zion" and the "Land of Israel", though the amount of effort that
should be spent towards such an aim was a matter of dispute. The hopes and yearnings of Jews living in exile are an important theme of the Jewish belief system.
After the Jews were expelled from Spain in 1492, some communities settled in Palestine. During the 16th century, Jewish communities struck roots in the Four
Holy Cities—Jerusalem, Tiberias, Hebron, and Safed—and in 1697, Rabbi Yehuda Hachasid led a group of 1,500 Jews to Jerusalem. In the second half of the 18th
century, Eastern European opponents of Hasidism, known as the Perushim, settled in Palestine.
</item 88>

<item 89>
Greece
Greece is strategically located at the crossroads of Europe, Asia, and Africa. Situated on the southern tip of the Balkan peninsula, it shares land borders with
Albania to the northwest, the Republic of Macedonia and Bulgaria to the north and Turkey to the northeast. Greece consists of nine geographic regions:
Macedonia, Central Greece, the Peloponnese, Thessaly, Epirus, the Aegean Islands (including the Dodecanese and Cyclades), Thrace, Crete, and the Ionian Islands.
The Aegean Sea lies to the east of the mainland, the Ionian Sea to the west, and the Mediterranean Sea to the south. Greece has the longest coastline on the
Mediterranean Basin and the 11th longest coastline in the world at 13,676 km (8,498 mi) in length, featuring a vast number of islands, of which 227 are
inhabited. Eighty percent of Greece is mountainous, with Mount Olympus being the highest peak at 2,918 metres (9,573 ft).
</item 89>

<item 90>
Wilkes Land
Wilkes Land is a large district of land in eastern Antarctica, formally claimed by Australia as part of the Australian Antarctic Territory, though the validity
of this claim has been placed for the period of the operation of the Antarctic Treaty, to which Australia is a signatory. It fronts on the southern Indian Ocean
between Queen Mary Coast and Adelie Land, extending from Cape Hordern in 100°31' E to Pourquoi Pas Point, in 136°11' E. The region extends as a sector about
2600 km towards the South Pole, with an estimated land area of 2,600,000 km², mostly glaciated. It is further subdivided in the following coastal areas which
can also be thought of as sectors extending to the South Pole:
</item 90>

<item 91>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 91>

<item 92>
Iran
Iran has an area of 1,648,195 km2 (636,372 sq mi). Iran lies between latitudes 24° and 40° N, and longitudes 44° and 64° E. Its borders are with Azerbaijan (611
km or 380 mi, with Azerbaijan-Naxcivan exclave, 179 km or 111 mi) and Armenia (35 km or 22 mi) to the north-west; the Caspian Sea to the north; Turkmenistan
(992 km or 616 mi) to the north-east; Pakistan (909 km or 565 mi) and Afghanistan (936 km or 582 mi) to the east; Turkey (499 km or 310 mi) and Iraq (1,458 km
or 906 mi) to the west; and finally the waters of the Persian Gulf and the Gulf of Oman to the south.
</item 92>

<item 93>
Star of David
The flag of Israel, depicting a blue Star of David on a white background, between two horizontal blue stripes was adopted on October 28, 1948, five months after
the country's establishment. The origins of the flag's design date from the First Zionist Congress in 1897; the flag has subsequently been known as the ``flag
of Zion ''.
</item 93>

<item 94>
Israel
The following day, the armies of four Arab countries—Egypt, Syria, Transjordan and Iraq—entered what had been British Mandatory Palestine, launching the 1948
Arab–Israeli War; Contingents from Yemen, Morocco, Saudi Arabia and Sudan joined the war. The apparent purpose of the invasion was to prevent the establishment
of the Jewish state at inception, and some Arab leaders talked about driving the Jews into the sea. According to Benny Morris, Jews felt that the invading Arab
armies aimed to slaughter the Jews. The Arab league stated that the invasion was to restore law and order and to prevent further bloodshed.
</item 94>

<item 95>
Hevel Eilot Regional Council
Hevel Eilot Regional Council (, "Mo'atza Azorit Hevel Eilot") is a regional council in the Southern District of Israel, near the city of Eilat. It is the
southernmost regional council in Israel.
</item 95>

<item 96>
Indian River (New Hampshire)
The Indian River is a long river located in western New Hampshire in the United States. The river is a tributary of the Mascoma River, which in turn flows to
the Connecticut River and ultimately Long Island Sound.
</item 96>

<item 97>
Rock Island (Nunavut)
Rock Island is an uninhabited island in the Qikiqtaaluk Region of Nunavut, Canada. It is located in Davis Strait, southeast of Baffin Island's Cumberland
Peninsula and north of Auyuittuq National Park Reserve. Other islands in the immediate vicinity include Kekertaluk Island, Nedlukseak Island, Nudlung Island,
Pilektuak Island, and Satigsun Island.
</item 97>

<item 98>
Israel
Israel is served by two international airports, Ben Gurion International Airport, the country's main hub for international air travel near Tel Aviv-Yafo, Ovda
Airport in the south, as well as several small domestic airports. Ben Gurion, Israel's largest airport, handled over 12.1 million passengers in 2010. On the
Mediterranean coast, Haifa Port is the country's oldest and largest port, while Ashdod Port is one of the few deep water ports in the world built on the open
sea. In addition to these, the smaller Port of Eilat is situated on the Red Sea, and is used mainly for trading with Far East countries.
</item 98>

<item 99>
Lake Jabs
Lake Jabs is a small lake next east of Club Lake in the central part of Breidnes Peninsula, Vestfold Hills, Antarctica. The area was photographed by U.S. Navy
Operation Highjump (1946–47), Australian National Antarctic Research Expeditions (1954–58) and the Soviet Antarctic Expedition (1956). The lake was named by the
Antarctic Names Committee of Australia after B.V. Jabs, a weather observer at nearby Davis Station in 1961.
</item 99>

<item 100>
East Redonda Island
East Redonda Island is a coastal island in British Columbia, Canada, part of the Discovery Islands archipelago. It lies just to the north of Desolation Sound
Marine Park, which is located off the north end of the Malaspina Peninsula at the mouth of Toba Inlet within Electoral Area C of the Strathcona Regional
District.
</item 100>
=== END ITEM id=94cac9011d8072e4 ===
