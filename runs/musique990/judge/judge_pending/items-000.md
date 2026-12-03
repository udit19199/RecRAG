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

=== ITEM id=2b5bfa5d3a066734 ===
Gold sentences and facts:
Sentence 0: Nada () is a town in Danzhou city, Hainan province, China. Nada was established more than 400 years ago, and has been the administrative seat and urban center of Danzhou (formerly Dan County) since 1958. It has a population of 220,000 as of 2010.
  Fact 0.0: Nada is a town in Danzhou city, Hainan province, China.
  Fact 0.1: Nada was established more than 400 years ago.
  Fact 0.2: Nada has been the administrative seat of Danzhou since 1958.
  Fact 0.3: Nada has been the urban center of Danzhou since 1958.
  Fact 0.4: Danzhou was formerly Dan County.
  Fact 0.5: Nada has a population of 220,000 as of 2010.
Sentence 1: The EP-3 was operating about away from the PRC island province of Hainan, and about away from the Chinese military installation in the Paracel Islands, when it was intercepted by two J-8 fighters. A collision between the EP-3 and one of the J-8s caused the death of a PRC pilot, and the EP-3 was forced to make an emergency landing on Hainan. The 24 crew members were detained and interrogated by the Chinese authorities until a statement was delivered by the United States government regarding the incident. The exact phrasing of this document was intentionally ambiguous and allowed both countries to save face while defusing a potentially volatile situation between militarily strong regional states.
  Fact 1.0: The EP-3 was operating away from the PRC island province of Hainan.
  Fact 1.1: The EP-3 was operating away from the Chinese military installation in the Paracel Islands.
  Fact 1.2: The EP-3 was intercepted by two J-8 fighters.
  Fact 1.3: A collision between the EP-3 and one of the J-8s caused the death of a PRC pilot.
  Fact 1.4: The EP-3 was forced to make an emergency landing on Hainan.
  Fact 1.5: The 24 EP-3 crew members were detained and interrogated by Chinese authorities until a statement was delivered by the United States government regarding the incident.
  Fact 1.6: The exact phrasing of the United States government's statement was intentionally ambiguous.
  Fact 1.7: The statement allowed both countries to save face.
  Fact 1.8: The statement defused a potentially volatile situation between militarily strong regional states.

Retrieved items:
<item 1>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 1>

<item 2>
Bedard Aspen Provincial Park
Bedard Aspen Provincial Park is a provincial park in British Columbia, Canada, located in the Cornwall Hills to the west of Cache Creek-Ashcroft in that
province's Thompson Country region. The valley of Hat Creek is to its west.
</item 2>

<item 3>
North Island College
North Island College (NIC) is a community college located primarily on Vancouver Island, British Columbia, Canada. NIC facilities include four campuses and
three centres serving a population of 157,000 and a geographic region of 80,000 square kilometers.
</item 3>

<item 4>
Iceberg Peak
Iceberg Peak is a mountain located on Vancouver Island, British Columbia, Canada. Within the boundaries of Strathcona Provincial Park, this peak lies at the
south end of Rees Ridge. Mount Celeste lies at the north end of this ridge.
</item 4>

<item 5>
Australia
Each state and major mainland territory has its own parliament — unicameral in the Northern Territory, the ACT and Queensland, and bicameral in the other
states. The states are sovereign entities, although subject to certain powers of the Commonwealth as defined by the Constitution. The lower houses are known as
the Legislative Assembly (the House of Assembly in South Australia and Tasmania); the upper houses are known as the Legislative Council. The head of the
government in each state is the Premier and in each territory the Chief Minister. The Queen is represented in each state by a governor; and in the Northern
Territory, the Administrator. In the Commonwealth, the Queen's representative is the Governor-General.The Commonwealth Parliament also directly administers the
following external territories: Ashmore and Cartier Islands; Australian Antarctic Territory; Christmas Island; Cocos (Keeling) Islands; Coral Sea Islands; Heard
Island and McDonald Islands; and Jervis Bay Territory, a naval base and sea port for the national capital in land that was formerly part of New South Wales. The
external territory of Norfolk Island previously exercised considerable autonomy under the Norfolk Island Act 1979 through its own legislative assembly and an
Administrator to represent the Queen.
</item 5>

<item 6>
College Place, Washington
College Place is a city in Walla Walla County, Washington, United States next to Walla Walla, Washington. The population was 8,765 at the time of the 2010
census.
</item 6>

<item 7>
Northwest Territories
Located in northern Canada, the territory borders Canada's two other territories, Yukon to the west and Nunavut to the east, as well as three provinces: British
Columbia to the southwest, and Alberta and Saskatchewan to the south. It possibly meets Manitoba at a quadripoint to the extreme southeast, though surveys have
not been completed. It has a land area of 1,183,085 km2 (456,792 sq mi).Geographical features include Great Bear Lake, the largest lake entirely within Canada,
and Great Slave Lake, the deepest body of water in North America at 614 m (2,014 ft), as well as the Mackenzie River and the canyons of the Nahanni National
Park Reserve, a national park and UNESCO World Heritage Site. Territorial islands in the Canadian Arctic Archipelago include Banks Island, Borden Island, Prince
Patrick Island, and parts of Victoria Island and Melville Island. Its highest point is Mount Nirvana near the border with Yukon at an elevation of 2,773 m
(9,098 ft).
</item 7>

<item 8>
Cape Verde
Cape Verde ( (listen)) or Cabo Verde ( (listen), ) (Portuguese: Cabo Verde, pronounced [ˈkabu ˈveɾdɨ]), officially the Republic of Cabo Verde, is an island
country spanning an archipelago of 10 volcanic islands in the central Atlantic Ocean. It forms part of the Macaronesia ecoregion, along with the Azores, Canary
Islands, Madeira, and the Savage Isles. In ancient times these islands were referred to as "the Islands of the Blessed" or the "Fortunate Isles". Located 570
kilometres (350 mi) west of the Cape Verde Peninsula off the coast of Northwest Africa, the islands cover a combined area of slightly over 4,000 square
kilometres (1,500 sq mi).
</item 8>

<item 9>
Blaine, Washington
Blaine is a city in Whatcom County, Washington, United States. The city's northern boundary is the Canada–US border. The Peace Arch international monument lies
partly in Blaine and partly in Canada. The population was 4,684 at the 2010 census. Since Blaine is located right on the border with Canada, it is the
northernmost city on Interstate 5, while the southernmost city is San Ysidro, California.
</item 9>

<item 10>
Ngiwal
Ngiwal is one of the sixteen states of Palau. It has a population of 223 (census 2005) and an area of 26 km². The administrative center is Ngerkeai.
</item 10>

<item 11>
Norfolk Island
nf
</item 11>

<item 12>
George Island Light
George Island Light is a lighthouse located on George Island that lies in the middle of the North Basin of Lake Winnipeg in the Canadian province of Manitoba.
It is located approximately north from Winnipeg, and approximately halfway between the shore communities of Grand Rapids and Poplar River.
</item 12>

<item 13>
Dorset Island
Dorset Island or Cape Dorset Island is one of the Canadian Arctic islands located in Hudson Strait, Nunavut, Canada. It lies off the Foxe Peninsula area of
southwestern Baffin Island in the Qikiqtaaluk Region. It is serviced by an airport and a harbour.
</item 13>

<item 14>
51st state
Other less likely contenders are Guam and the United States Virgin Islands, both of which are unincorporated organized territories of the United States. Also,
the Northern Mariana Islands and American Samoa, an unorganized, unincorporated territory, could both attempt to gain statehood. Some proposals call for the
Virgin Islands to be admitted with Puerto Rico as one state (often known as the proposed "Commonwealth of Prusvi", for Puerto Rico/U.S. Virgin Islands, or as
"Puerto Virgo"), and for the amalgamation of U.S. territories or former territories in the Pacific Ocean, in the manner of the "Greater Hawaii" concept of the
1960s. Guam and the Northern Mariana Islands would be admitted as one state, along with Palau, the Federated States of Micronesia, and the Marshall Islands
(although these latter three entities are now separate sovereign nations, which have Compact of Free Association relationships with the United States).
</item 14>

<item 15>
Confederation Bridge
The Confederation Bridge (French: Pont de la Confédération) spans the Abegweit Passage of Northumberland Strait. It links Prince Edward Island with mainland New
Brunswick, Canada. Before its official naming, Prince Edward Islanders often referred to the bridge as the ``Fixed Link ''. Construction took place from October
1993 to May 1997 and cost C $1.3 billion. The 12.9 - kilometre (8 mi) bridge opened on May 31, 1997.
</item 15>

<item 16>
Comox Valley
The Comox Valley is a region on the east coast of Vancouver Island, British Columbia, Canada, that includes the city of Courtenay, the town of Comox, the
village of Cumberland, and the unincorporated settlements of Royston, Union Bay, Fanny Bay, Black Creek and Merville. The communities of Denman Island and
Hornby Island are also considered part of the Comox Valley. The Comox Valley contains the 61st largest metropolitan area in Canada with a population of about
54,000.
</item 16>

<item 17>
Kon Tum Province
Kon Tum Province lies in the Central Highlands region of Vietnam and shares borders with Laos and Cambodia. It has an area of 9,934 square km and a population
of approximately 530,000. The economy is primarily agricultural.
</item 17>

<item 18>
Saint Helena
Executive authority in Saint Helena is vested in Queen Elizabeth II and is exercised on her behalf by the Governor of Saint Helena. The Governor is appointed by
the Queen on the advice of the British government. Defence and Foreign Affairs remain the responsibility of the United Kingdom.
</item 18>

<item 19>
Ambelau
Ambelau or Ambalau is a volcanic island in the Banda Sea within Maluku Islands of Indonesia. The island forms an administrative district () which is part of the
South Buru Regency () of Maluku province (), Indonesia. It has a land area of 201.7 km, and had a population of 6,846 at the 2010 Census. The administrative
center is Wailua, a settlement located at the south of the island. About half of the island's population is composed of indigenous Ambelau people who speak
Ambelau language; the other half are mostly immigrants from the nearby Maluku Islands and Java.
</item 19>

<item 20>
Territory of Papua
In 1949, the Territory and the Territory of New Guinea were established in an administrative union by the name of the Territory of Papua and New Guinea. That
administrative union was renamed as Papua New Guinea in 1971. Notwithstanding that it was part of an administrative union, the Territory of Papua at all times
retained a distinct legal status and identity; it was a Possession of the Crown whereas the Territory of New Guinea was initially a League of Nations mandate
territory and subsequently a United Nations trust territory. This important legal and political distinction remained until the advent of the Independent State
of Papua New Guinea in 1975.
</item 20>

<item 21>
Garden City, South Carolina
Garden City, sometimes known as Garden City Beach, is a census-designated place (CDP) in Horry County, South Carolina, United States. The population was 9,209
at the 2010 census. Garden City Beach is located directly south of Surfside Beach. The developed part of the beach extends south beyond the limits of the Garden
City CDP, into Georgetown County, and ends on a peninsula at the mouth of Murrells Inlet.
</item 21>

<item 22>
Pelican Rapids, Manitoba
Pelican Rapids is a community in the Canadian province of Manitoba. The Shoal River 65A Indian Reserve is adjacent to the community and is home to some members
of the Sapotaweyak Cree Nation.
</item 22>

<item 23>
Clerke Rocks
The Clerke Rocks are a group of small rocky islands some southeast of South Georgia that extend from east to west. The Clerke Rocks include The Office Boys ()
at the northeastern end and Nobby (Spanish: "Islote Llamativo" or "Roca Notable") at the southeastern end of the group. The islands belong to the British
Overseas Territory of South Georgia and the South Sandwich Islands and are also claimed by Argentina as part of Tierra del Fuego Province.
</item 23>

<item 24>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 24>

<item 25>
Hainan Island incident
The EP-3 was operating about away from the PRC island province of Hainan, and about away from the Chinese military installation in the Paracel Islands, when it
was intercepted by two J-8 fighters. A collision between the EP-3 and one of the J-8s caused the death of a PRC pilot, and the EP-3 was forced to make an
emergency landing on Hainan. The 24 crew members were detained and interrogated by the Chinese authorities until a statement was delivered by the United States
government regarding the incident. The exact phrasing of this document was intentionally ambiguous and allowed both countries to save face while defusing a
potentially volatile situation between militarily strong regional states.
</item 25>

<item 26>
Isla Palenque
Isla Palenque is located off the western Pacific shore of Panama, near the border of Costa Rica, in the Gulf of Chiriquí. Isla Boca Brava is just to the north,
connected to Isla Palenque by a tombolo. The island is approximately , with of coastline and over of beaches. Most of the island is covered with mature tropical
forest; other ecosystems on the island include mangroves, lagoons, and littoral forest.
</item 26>

<item 27>
Khong Island
Khong Island or Don Khong is the largest island and the seat of administration in the Si Phan Don riverine archipelago located in the Mekong River, Khong
District, Champasak Province, southern Laos.
</item 27>

<item 28>
Provinces and territories of Canada
The provinces and territories of Canada are the administrative divisions that are responsible for the delivery of sub-national governance within the
geographical areas of Canada under the authority of the Canadian Constitution. In the 1867 Canadian Confederation, three provinces of British North America --
New Brunswick, Nova Scotia and the Province of Canada (which, upon Confederation, was divided into Ontario and Quebec) -- were united to form a federated
colony, which eventually became a sovereign nation in the next century. Over its history, Canada's international borders have changed several times, and the
country has grown from the original four provinces to the current ten provinces and three territories. The ten provinces are Alberta, British Columbia,
Manitoba, New Brunswick, Newfoundland and Labrador, Nova Scotia, Ontario, Prince Edward Island, Quebec, and Saskatchewan. Several of the provinces were former
British colonies, and Quebec was originally a French colony, while others were added as Canada grew. The three territories are Northwest Territories, Nunavut,
and Yukon, which govern the rest of the area of the former British North America. Together, the provinces and territories make up the world's second - largest
country by area.
</item 28>

<item 29>
Valdes Peninsula
The coastline is inhabited by marine mammals, like sea lions, elephant seals and fur seals. Southern right whales can be found in Golfo Nuevo and Golfo San
José, protected bodies of water located between the peninsula and the Patagonian mainland. These baleen whales come here between May and December, for mating
and giving birth, because the water in the gulf is quieter and warmer than in the open sea. Orcas can be found off the coast, in the open sea off the peninsula.
In this area, they are known to beach themselves on shore to capture sea lions and elephant seals.
</item 29>

<item 30>
Guam
Guam (i/ˈɡwɑːm/ or /ˈɡwɒm/; Chamorro: Guåhån;[needs IPA] formally the Territory of Guam) is an unincorporated and organized territory of the United States.
Located in the northwestern Pacific Ocean, Guam is one of five American territories with an established civilian government. The capital city is Hagåtña, and
the most populous city is Dededo. In 2015, 161,785 people resided on Guam. Guamanians are American citizens by birth. Guam has an area of 544 km2 (210 sq mi)
and a density of 297/km² (770/sq mi). It is the largest and southernmost of the Mariana Islands, and the largest island in Micronesia. Among its municipalities,
Mongmong-Toto-Maite has the highest density at 1,425/km² (3,691/sq mi), whereas Inarajan and Umatac have the lowest density at 47/km² (119/sq mi). The highest
point is Mount Lamlam at 406 meters (1,332 ft) above sea level.
</item 30>

<item 31>
Tumaraa
Tumaraa is a commune of French Polynesia, an overseas territory of France in the Pacific Ocean. The commune of Tumaraa is located on the island of Raiatea, in
the administrative subdivision of the Leeward Islands, themselves part of the Society Islands. At the 2017 census it had a population of 3,721, making it the
least populous commune on Raiatea.
</item 31>

<item 32>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 32>

<item 33>
Pine Island (Ontario)
Pine Island is an island of Northern Ontario, Canada, in the northwestern portion of Lake Huron, near the mouth of the St. Marys River, which connects Lake
Huron with Lake Superior. It has a mix of year-round and seasonal (cottage) residents. Some of them live near the island; and some of those neighbors live on
other smaller islands nearby. During the night, a nearby lighthouse blinks with an interval of approximately 3 seconds. The lighthouse is located on Matthew's
Island, used seasonally by the Matthew's family. This island is geographically close to St. Joseph Island.
</item 33>

<item 34>
Cascade City
Cascade City or Cascade was a Canadian Pacific Railway construction era boom town in the Boundary Country of the West Kootenay region of British Columbia,
Canada. Because of its location near the Canada–United States border, it was also called the "Gateway to the Boundary Country".
</item 34>

<item 35>
Paea
Paea is a commune in the suburbs of Papeete in French Polynesia, an overseas territory of France in the southern Pacific Ocean. Paea is located on the island of
Tahiti, in the administrative subdivision of the Windward Islands, themselves part of the Society Islands. At the 2017 census it had a population of 13,021.
</item 35>

<item 36>
Joinville Island group
Joinville Island group is a group of antarctic islands, lying off the northeastern tip of the Antarctic Peninsula, from which Joinville Island group is
separated by the Antarctic Sound. Joinville Island, located at , is the largest island of the Joinville Island group. Immediately north of Joinville Island and
separated by Larsen Channel lies D'Urville Island, Antarctica, the northernmost island of the Joinville Island group, being located at .
</item 36>

<item 37>
Naselle, Washington
Naselle is a census-designated place (CDP) in Pacific County, Washington, United States. The population was 419 at the 2010 census. Though very near Columbia
River's estuary, the valley's Naselle River flows west into nearby Willapa Bay and then into the Pacific Ocean. Close about the town lie the evergreen-covered
Willapa Hills. The river's name has been spelled Nasel and Nasal. An early settler along the river called it the Kenebec. The name comes from the Nisal Indians,
a Chinookan tribe formerly residing on the river.
</item 37>

<item 38>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 38>

<item 39>
East Timor
Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto:
Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:``
Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34
° S 125.34 ° E ﻿ / - 8.34; 125.
</item 39>

<item 40>
51st state
Such a state would have a population of 412,381 (slightly lower than Wyoming's population) and a land area of 911.82 square miles (2,361.6 km2) (slightly
smaller than Rhode Island). American Samoa could possibly be part of such a state, increasing the population to 467,900 and the area to 988.65 square miles
(2,560.6 km2). Radio Australia, in late May 2008, issued signs of Guam and the Northern Mariana Islands becoming one again and becoming the 51st state.
</item 40>

<item 41>
Dyas Island
Whisler Island is an uninhabited island within Qikiqtaaluk Region, Nunavut, Canada. An island within an island, it is located in Lake Hazen on Ellesmere Island
within Quttinirpaaq National Park. It lies opposite Wagon Hill.
</item 41>

<item 42>
Champlain, Quebec
Champlain is a municipality, located in Les Chenaux Regional County Municipality and the administrative region the Mauricie, in the province of Quebec, Canada.
Located on the north shore of St. Lawrence River, Champlain is also part of the metropolitan area of Trois-Rivières.
</item 42>

<item 43>
San Clemente, Chile
San Clemente is a city and commune administered by the municipality of San Clemente, located in the Talca Province of Chile's Maule Region.
</item 43>

<item 44>
Emory Creek Provincial Park
Emory Creek Provincial Park is a provincial park in British Columbia, Canada, located on the west side of the Fraser River just south of the town of Yale. It
commemorates the location of a large boomtown, variously known as Emory, Emory Bar or Emory City, that first rose during the Fraser Canyon Gold Rush but became
a major construction town during the building of the Canadian Pacific Railway in the 1880s.
</item 44>

<item 45>
Partridge Lake (BC-Yukon)
Partridge Lake is a lake in the Yukon and British Columbia, Canada that is part of the Bering Sea drainage basin. The primary inflow, at the south, and outflow,
at the north, is the Partridge River, which flows via Bennett Lake, the Nares River, Tagish Lake, the Tagish River and the Yukon River to the Bering Sea. A
secondary inflow, at the southwest, is Jones Creek.
</item 45>

<item 46>
Five Fingers Group
The Five Fingers Group (also known as "The Five Fingers") is a group of summits on the divide between Pitt Lake and Coquitlam Lake and north of Widgeon Lake, in
British Columbia, Canada. The nearest populated areas are Anmore and Coquitlam. The peaks, all part of the same massif, are named for the fingers of a hand, but
none of the names are official
</item 46>

<item 47>
Pennell Coast
Pennell Coast is that portion of the coast of Antarctica between Cape Williams and Cape Adare. To the west of Cape Williams lies Oates Coast, and to the east
and south of Cape Adare lies Borchgrevink Coast. Named by New Zealand Antarctic Place-Names Committee (NZ-APC) in 1961 after Lieutenant Harry Pennell, Royal
Navy, commander of the Terra Nova, the expedition ship of the British Antarctic Expedition, 1910-13. Pennell engaged in oceanographic work in the Ross Sea
during this period. In February 1911 he sailed along this coast in exploration and an endeavor to land the Northern Party led by Lieutenant Victor Campbell.
</item 47>

<item 48>
Sarangani Bay
Sarangani Bay is a bay located on the southern tip of Mindanao in the Philippines. It opens up to the Celebes Sea on the Pacific Ocean. General Santos City, one
of the Philippines most important cities and ports, is located at the head of the bay, making the bay one of the busiest and often the sight of shipping
accidents. The province of Sarangani, created in 1992, is named after the bay.
</item 48>

<item 49>
Saanich—Gulf Islands
Saanich—Gulf Islands is a federal electoral district in British Columbia, Canada, that has been represented in the House of Commons of Canada since 1988. It is
named for its geographical location across the Gulf Islands and Saanich Peninsula in the Vancouver Island region.
</item 49>

<item 50>
Port Blair
Port Blair (pronunciation (help info)) is the capital of the Andaman and Nicobar Islands, a union territory of India situated in the Bay of Bengal. It is also
the local administrative sub-division (tehsil) of the islands, the headquarters for the district of South Andaman, and is the territory's only notified town. It
houses the headquarters of the Andaman and Nicobar Police and the Andaman and Nicobar Command, the first integrated tri-command of the armed forces of India.
</item 50>

<item 51>
Special economic zones of China
Since 1980, China has established special economic zones in Shenzhen, Zhuhai and Shantou in Guangdong Province and Xiamen in Fujian Province, and designated the
entire province of Hainan as a special economic zone. In August 1980, the National People's Congress (NPC) passed ``Regulations for The Special Economy Zone of
Guangdong Province ''and officially designated a portion of Shenzhen as the Shenzhen Special Economy Zone (SSEZ).
</item 51>

<item 52>
Thousand Islands National Park
Thousand Islands National Park (established 1904), formerly known as the St. Lawrence Islands National Park, is located on the 1000 Islands Parkway in the
Thousand Islands Region of the Saint Lawrence River. The islands are actually the worn-down tops of ancient mountains. This region, the Frontenac Axis, connects
the Canadian Shield from Algonquin Park in Ontario to the Adirondack Mountains in New York.
</item 52>

<item 53>
Rock Island (Nunavut)
Rock Island is an uninhabited island in the Qikiqtaaluk Region of Nunavut, Canada. It is located in Davis Strait, southeast of Baffin Island's Cumberland
Peninsula and north of Auyuittuq National Park Reserve. Other islands in the immediate vicinity include Kekertaluk Island, Nedlukseak Island, Nudlung Island,
Pilektuak Island, and Satigsun Island.
</item 53>

<item 54>
South Cotabato
General Santos, located on the shores of Sarangani Bay, is the most populous city in the region, but is governed independently from the province. The province
of Sarangani used to be part of South Cotabato until it was made an independent province in 1992.
</item 54>

<item 55>
Ontario Provincial Confederation of Regions Party
The Ontario Provincial Confederation of Regions Party is a minor political party in Ontario, Canada, the provincial branch of the now-defunct Confederation of
Regions Party of Canada. The party was founded in 1989, around the time the federal CoR was dissolved, and remains the last Confederation of Regions Party in
Canada.
</item 55>

<item 56>
Cayman Islands
The Cayman Islands (/ ˈkeɪmən / or / keɪˈmæn /) is an autonomous British Overseas Territory in the western Caribbean Sea. The 264 - square - kilometre (102 -
square - mile) territory comprises the three islands of Grand Cayman, Cayman Brac and Little Cayman located south of Cuba, northeast of Costa Rica, north of
Panama, east of Mexico and northwest of Jamaica. Its population is approximately 60,765, and its capital is George Town.
</item 56>

<item 57>
Isles of Scilly
The population of all the islands at the 2011 census was 2,203. Scilly forms part of the ceremonial county of Cornwall, and some services are combined with
those of Cornwall. However, since 1890, the islands have had a separate local authority. Since the passing of the Isles of Scilly Order 1930, this authority has
had the status of a county council and today is known as the Council of the Isles of Scilly.
</item 57>

<item 58>
Brunei
Brunei ( ), officially the Nation of Brunei, the Abode of Peace (, Jawi: ), is a country located on the north coast of the island of Borneo in Southeast Asia.
Apart from its coastline with the South China Sea, the country is completely surrounded by the Malaysian state of Sarawak. It is separated into two parts by the
Sarawak district of Limbang. Brunei is the only sovereign state completely on the island of Borneo; the remainder of the island's territory is divided between
the nations of Malaysia and Indonesia. Brunei's population was in .
</item 58>

<item 59>
Watson Island (British Columbia)
Watson Island is an island in the Queen Charlotte Strait region of the Central Coast of British Columbia, Canada, located to the north of North Broughton Island
in the entrance to Mackenzie Sound.
</item 59>

<item 60>
Tsili Tsili Airfield
Tsili Tsili (Tsile-Tsile) Airfield is a former World War II airfield in Morobe Province, Papua New Guinea. The airfield was abandoned after the war and today
has almost totally returned to its natural state.
</item 60>

<item 61>
Lac-Pythonga, Quebec
Lac-Pythonga is an unorganized territory in the Outaouais region of Quebec, Canada. It surrounds Lake Pythonga and is the largest of the five unorganized
territories in the La Vallée-de-la-Gatineau Regional County Municipality.
</item 61>

<item 62>
Burnt Pine
Burnt Pine (Norfuk language "Ban Pain") is the largest town on Norfolk Island (in the Pacific Ocean located between Australia, New Zealand and New Caledonia).
It is the main commercial hub of the island, and travel from one side of the island to another generally involves passing through Burnt Pine as the island's
sole thoroughfare runs through the town's centre.
</item 62>

<item 63>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 63>

<item 64>
Moorea-Maiao
Moorea-Maiao is a commune of French Polynesia, an overseas territory of France in the Pacific Ocean. The commune is in the administrative subdivision of the
Windward Islands. At the 2017 census it had a population of 17,816.
</item 64>

<item 65>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 65>

<item 66>
Charlton Island
Charlton Island is an uninhabited island located in James Bay, Qikiqtaaluk Region, Nunavut, Canada. Located northwest of Rupert Bay, it has an area of .
</item 66>

<item 67>
Lumaco
Lumaco is a town and commune in Malleco Province in the Araucanía Region of Chile. Its name in Mapudungun means "water of "luma"". Lumaco is located to
northeast of Temuco and from Angol. It shares a boundary to the north with the communes of Purén and Los Sauces, to the east with Traiguén and Galvarino, to the
south with Cholchol and Carahue in Cautin Province, and the west with Tirúa and Contulmo in the Arauco Province of the Biobío Region.
</item 67>

<item 68>
Australia
In 2015, the Commonwealth Parliament abolished self-government, integrating Norfolk Island into the Australian tax and welfare systems and replacing its
legislative assembly with a council. Macquarie Island is administered by Tasmania, and Lord Howe Island by New South Wales.
</item 68>

<item 69>
Remire-Montjoly
Remire-Montjoly is a suburb of Cayenne, the capital "préfecture" and largest city of French Guiana. It is located to the south-east of Cayenne. Residential
districts are located along some of the best beaches in the Cayenne area.
</item 69>

<item 70>
East Redonda Island
East Redonda Island is a coastal island in British Columbia, Canada, part of the Discovery Islands archipelago. It lies just to the north of Desolation Sound
Marine Park, which is located off the north end of the Malaspina Peninsula at the mouth of Toba Inlet within Electoral Area C of the Strathcona Regional
District.
</item 70>

<item 71>
Wollaston Peninsula
The Wollaston Peninsula (previously, Wollaston Land) is a west-pointing peninsula located on southwestern Victoria Island, Canada. It is bordered by Prince
Albert Sound to the north, Amundsen Gulf to the west and Dolphin and Union Strait to the south. Most of the peninsula lies in Nunavut's Kitikmeot Region but a
smaller portion lies within the Northwest Territories's Inuvik Region. The peninsula is long, and between wide. Its westernmost point is Cape Baring.
</item 71>

<item 72>
Lot 66, Prince Edward Island
Lot 66 is a township in Kings County, Prince Edward Island, Canada. It is part of St. George's Parish. Lot 66 was not distributed in the 1767 land lottery, but
was reserved as demesne lands of the Crown.
</item 72>

<item 73>
Seaport Centre
Seaport Centre is a high-tech business park located in Redwood City, California, United States, and as of 2007 is one of the largest biotechnology research
complexes in the San Francisco Bay Area.
</item 73>

<item 74>
Norfolk Island
Territory of Norfolk Island Teratri a 'Norf'k Ailen (Norfuk) Flag Coat of arms Motto: ``Inasmuch ''Anthem:`` God Save the Queen'' (official) ``Come ye Blessed
''Status External Territory Capital Kingston 29 ° 02 ′ S 167 ° 57 ′ E ﻿ / ﻿ 29.03 ° S 167.95 ° E ﻿ / - 29.03; 167.95 Largest city Burnt Pine Official languages
English Norfuk Demonym Norfolk Islander Sovereign state Australia Government part of Australia Monarch Elizabeth II Administrator Eric Hutchinson Establishment
Separation from Colony of Tasmania 1 November 1856 Transfer of Territory from UK to Australia 1 July 1914 Area Total 34.6 km (13.4 sq mi) Water (%) negligible
Population 2016 census census 1,748 Density 61.9 / km (160.3 / sq mi) HDI (2008) 0.958 very high Currency Australian dollar (AUD) Time zone NFT (Norfolk Island
Time) (UTC + 11: 00) Drives on the left Calling code 672 ISO 3166 code NF Internet TLD.
</item 74>

<item 75>
Victoria (Australia)
The Premier of Victoria is the leader of the political party or coalition with the most seats in the Legislative Assembly. The Premier is the public face of
government and, with cabinet, sets the legislative and political agenda. Cabinet consists of representatives elected to either house of parliament. It is
responsible for managing areas of government that are not exclusively the Commonwealth's, by the Australian Constitution, such as education, health and law
enforcement. The current Premier of Victoria is Daniel Andrews.
</item 75>

<item 76>
Harmony Point
Harmony Point is a point which lies close west of Harmony Cove and forms the western extremity of Nelson Island, in the South Shetland Islands of Antarctica. It
was charted in 1935 by Discovery Investigations personnel on the "Discovery II", and named from association with Harmony Cove.
</item 76>

<item 77>
Twenty-First Army (Japan)
On October 12, the 18th and 104th Divisions landed, followed by command units the following day. By October 21, the provincial capital of Guangzhou was under
Japanese control. The IJA 5th Division continued to advance up the Pearl River and by November 5 had taken the city of Foshan. By the end of November, the
entire province was under Japanese control.
</item 77>

<item 78>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 78>

<item 79>
Duncan Islands
The Duncan Islands are a group of islands in the Torres Strait Islands archipelago, located northwest of the Bramble Channel of Torres Strait in Queensland,
Australia. The islands are situated north of Thursday Island and approximately southwest of Badu Island. The Duncan Islands are located within the Torres Strait
Island Region local government area.
</item 79>

<item 80>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 80>

<item 81>
Saint Helena
There are fifteen seats in the Legislative Council of Saint Helena, a unicameral legislature, in addition to a Speaker and a Deputy Speaker. Twelve of the
fifteen members are elected in elections held every four years. The three ex officio members are the Chief Secretary, Financial Secretary and Attorney General.
The Executive Council is presided over by the Governor, and consists of three ex officio officers and five elected members of the Legislative Council appointed
by the Governor. There is no elected Chief Minister, and the Governor acts as the head of government. In January 2013 it was proposed that the Executive Council
would be led by a "Chief Councillor" who would be elected by the members of the Legislative Council and would nominate the other members of the Executive
Council. These proposals were put to a referendum on 23 March 2013 where they were defeated by 158 votes to 42 on a 10% turnout.
</item 81>

<item 82>
Poplar Beach Resort Water Aerodrome
Poplar Beach Resort Water Aerodrome, , was located adjacent to Poplar Beach, British Columbia, Canada. The airport was listed as abandoned in the 15 March 2007
Canada Flight Supplement.
</item 82>

<item 83>
Saint Barthélemy
Saint Barthélemy was for many years a French commune forming part of Guadeloupe, which is an overseas region and department of France. Through a referendum in
2003, island residents sought separation from the administrative jurisdiction of Guadeloupe, and it was finally accomplished in 2007. The island of Saint
Barthélemy became an Overseas Collectivity (COM). A governing territorial council was elected for its administration, which has provided the island with a
certain degree of autonomy. The Hotel de Ville, which was the town hall, is now the Hotel de la Collectivité. A senator represents the island in Paris. St.
Barthélemy has retained its free port status.
</item 83>

<item 84>
Ap Lo Chun
Ap Lo Chun () is a small island in the New Territories of Hong Kong. It is located in Ap Chau Bay () between Ap Chau in the east and Sai Ap Chau in the west,
with the islet of Ap Tan Pai nearby in the northeast. It is under the administration of North District.
</item 84>

<item 85>
Arcadia, Nova Scotia
Arcadia is a small community in Nova Scotia, Canada, adjacent to the Town of Yarmouth. It was originally known as "Upper Chebogue" from its location on the
upper reaches of the tidal Chebogue River. The name was changed to Arcadia in 1863. While the word itself may be traced back to the Greek name for a land of
peace and contentment (see Arcadia (utopia)), the place name was suggested by the ship "Arcadia" built and launched there in 1817.
</item 85>

<item 86>
Guam
The Northern Mariana Islands had become a Japanese protectorate before the war. It was the Chamorros from the Northern Marianas who were brought to Guam to
serve as interpreters and in other capacities for the occupying Japanese force. The Guamanian Chamorros were treated as an occupied enemy by the Japanese
military. After the war, this would cause resentment between the Guamanian Chamorros and the Chamorros of the Northern Marianas. Guam's Chamorros believed their
northern brethren should have been compassionate towards them, whereas having been occupied for over 30 years, the Northern Mariana Chamorros were loyal to
Japan.
</item 86>

<item 87>
Jakarta
Jakarta is officially a province with special capital region status, yet is commonly referred to as a city. The Jakarta provincial government administers five
administrative cities and one administrative regency.
</item 87>

<item 88>
Thailand
Thailand (/ ˈtaɪlænd / TY - land), officially the Kingdom of Thailand and formerly known as Siam, is a country at the center of the Southeast Asian Indochinese
peninsula composed of 76 provinces. At 513,120 km (198,120 sq mi) and over 68 million people, Thailand is the world's 50th largest country by total area and the
21st-most - populous country. The capital and largest city is Bangkok, a special administrative area. Thailand is bordered to the north by Myanmar and Laos, to
the east by Laos and Cambodia, to the south by the Gulf of Thailand and Malaysia, and to the west by the Andaman Sea and the southern extremity of Myanmar. Its
maritime boundaries include Vietnam in the Gulf of Thailand to the southeast, and Indonesia and India on the Andaman Sea to the southwest. Although nominally a
constitutional monarchy and parliamentary democracy, the most recent coup in 2014 established a de facto military dictatorship.
</item 88>

<item 89>
Scott Island (Nunavut)
Scott Island is an uninhabited island in the Qikiqtaaluk Region of Nunavut, Canada. It is located in Baffin Bay, off the eastern coast of Baffin Island, in the
middle of Scott Inlet, north of the confluence of Clark Fiord and Gibbs Fiord which embrace Sillem Island.
</item 89>

<item 90>
St. John's, Newfoundland and Labrador
St. John's served as the capital city of the Colony of Newfoundland and the Dominion of Newfoundland before Newfoundland became Canada's tenth province in 1949.
The city now serves as the capital of Newfoundland and Labrador, therefore the provincial legislature is located in the city. The Confederation Building,
located on Confederation Hill, is home to the House of Assembly along with the offices for the Members of the House of Assembly (MHAs) and Ministers. The city
is represented by ten MHAs, four who are members of the governing Progressive Conservative Party, three that belong to the New Democratic Party (NDP), and three
that belong to the Liberal Party. Lorraine Michael, leader of the NDP since 2006, represents the district of Signal Hill-Quidi Vidi.
</item 90>

<item 91>
Portland-Simonds
Portland-Simonds is a provincial electoral district for the Legislative Assembly of New Brunswick, Canada. It was originally created for the 1995 provincial
election as Saint John Portland and its boundaries were altered slightly in 2006. It in the 2013 redrawing of boundaries its boundaries were moved significantly
southward into territory previously part of Saint John East; though the boundaries commission did not recommend a name change, a committee of the legislative
assembly later voted to change the name to Portland-Simonds.
</item 91>

<item 92>
Beaverdell
Beaverdell is an unincorporated settlement in the Monashee Country of the Southern Interior of British Columbia, Canada, which lies to the east of the Okanagan
Valley and north of the Boundary Country region. It is located midway along the West Kettle River between Kelowna and Rock Creek along British Columbia Highway
33.
</item 92>

<item 93>
Taputapuatea
Taputapuatea is a commune of French Polynesia, an overseas territory of France in the Pacific Ocean. The commune of Taputapuatea is located on the island of
Raiatea, in the administrative subdivision of the Leeward Islands, themselves part of the Society Islands. At the 2017 census it had a population of 4,792. In
2017 Taputapuatea along with Taputapuatea marae were inscribed on the UNESCO World Heritage Sites list.
</item 93>

<item 94>
Thomson Islet
Thomson Islet is an island a few hundred ms east of Tern Cliffs and the Jardine River Resource Reserve Jardine River National Park in the Great Barrier Reef
Marine Park Queensland, Australia, in the Cape York Peninsula about southeast of Bamaga.
</item 94>

<item 95>
Kiri Territory
Kiri Territory is an administrative region in the Mai-Ndombe District of Bandundu Province, Democratic Republic of the Congo. The headquarters is the town of
Kiri.
</item 95>

<item 96>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 96>

<item 97>
Guam
An infestation of the coconut rhinoceros beetle (CRB), Oryctes rhinoceros, was detected on Guam on September 12, 2007. CRB is not known to occur in the United
States except in American Samoa. Delimiting surveys performed September 13–25, 2007 indicated that the infestation was limited to Tumon Bay and Faifai Beach, an
area of approximately 900 acres (3.6 km2). Guam Department of Agriculture (GDA) placed quarantine on all properties within the Tumon area on October 5 and later
expanded the quarantine to about 2,500 acres (10 km2) on October 25; approximately 0.5 miles (800 m) radius in all directions from all known locations of CRB
infestation. CRB is native to Southern Asia and distributed throughout Asia and the Western Pacific including Sri Lanka, Upolu, Samoa, American Samoa, Palau,
New Britain, West Irian, New Ireland, Pak Island and Manus Island (New Guinea), Fiji, Cocos (Keeling) Islands, Mauritius, and Reunion.
</item 97>

<item 98>
Landing Cove
Landing Cove () is a cove north of Conroy Point on the northwest side of Moe Island in the South Orkney Islands, Antarctica. It was so named by the UK Antarctic
Place-Names Committee because the cove provides the only possible landing place for small boats on the island.
</item 98>

<item 99>
Pangi Territory
Pangi Territory is an administrative area in Maniema Province of the Democratic Republic of the Congo. The headquarters is the town of Pangi.
</item 99>

<item 100>
Norfolk Island
Norfolk Island is the only non-mainland Australian territory to have achieved self-governance. The Norfolk Island Act 1979, passed by the Parliament of
Australia in 1979, is the Act under which the island was governed until the passing of the Norfolk Island Legislation Amendment Act 2015. The Australian
government maintains authority on the island through an Administrator, currently Gary Hardgrave. From 1979 to 2015, a Legislative Assembly was elected by
popular vote for terms of not more than three years, although legislation passed by the Australian Parliament could extend its laws to the territory at will,
including the power to override any laws made by the assembly.
</item 100>
=== END ITEM id=2b5bfa5d3a066734 ===
