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

=== ITEM id=6b98d0320fb824bc ===
Gold sentences and facts:
Sentence 0: Marshall Islands International Airport , also known as Amata Kabua International Airport, is located in the western part of Rairok on the south side of Majuro Atoll, the capital of the Republic of the Marshall Islands. The airport was built during World War II (1943) on Anenelibw and Lokojbar islets. It replaced Majuro Airfield, a coral-surfaced airstrip at Delap Island near the eastern end of Majuro Atoll that had been originally constructed by Japanese occupation forces in 1942.
  Fact 0.0: Marshall Islands International Airport is also known as Amata Kabua International Airport.
  Fact 0.1: Marshall Islands International Airport is located in the western part of Rairok.
  Fact 0.2: The airport is located on the south side of Majuro Atoll.
  Fact 0.3: Majuro Atoll is the capital of the Republic of the Marshall Islands.
  Fact 0.4: The airport was built during World War II (1943).
  Fact 0.5: The airport was built on Anenelibw and Lokojbar islets.
  Fact 0.6: The airport replaced Majuro Airfield.
  Fact 0.7: Majuro Airfield was a coral-surfaced airstrip at Delap Island.
  Fact 0.8: Majuro Airfield was near the eastern end of Majuro Atoll.
  Fact 0.9: Majuro Airfield was originally constructed by Japanese occupation forces in 1942.
Sentence 1: Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro, with the first mosque opening in the capital in September 2012.
  Fact 1.0: The United Church of Christ (formerly Congregational) is a major religious group in the Marshall Islands with 51.5% of the population.
  Fact 1.1: The Assemblies of God is a major religious group in the Marshall Islands with 24.2% of the population.
  Fact 1.2: The Roman Catholic Church has 8.4% of the population of the Marshall Islands.
  Fact 1.3: The Church of Jesus Christ of Latter-day Saints (Mormons) has 8.3% of the population of the Marshall Islands.
  Fact 1.4: Bukot Nan Jesus (also known as Assembly of God Part Two) has 2.2% of the population of the Marshall Islands.
  Fact 1.5: Baptists have 1.0% of the population of the Marshall Islands.
  Fact 1.6: Seventh-day Adventists have 0.9% of the population of the Marshall Islands.
  Fact 1.7: Full Gospel has 0.7% of the population of the Marshall Islands.
  Fact 1.8: The Baha'i Faith has 0.6% of the population of the Marshall Islands.
  Fact 1.9: Persons without any religious affiliation account for a very small percentage of the population of the Marshall Islands.
  Fact 1.10: A small community of Ahmadiyya Muslims is based in Majuro.
  Fact 1.11: The first Ahmadiyya mosque in Majuro opened in the capital in September 2012.

Retrieved items:
<item 1>
Al-Aqsa Mosque
Al - Aqsa Mosque (Arabic: المسجد الاقصى ‎ ‎ Al - Masjid al - 'Aqṣā, IPA: (ʔælˈmæsdʒɪd ælˈʔɑqsʕɑ) (listen), ``the Farthest Mosque ''), also known as Al - Aqsa
and Bayt al - Maqdis, is the third holiest site in Islam and is located in the Old City of Jerusalem. Whilst the entire site on which the silver - domed mosque
sits, along with the Dome of the Rock, seventeen gates, and four minarets, was itself historically known as the Al - Aqsa Mosque, today a narrower definition
prevails, and the wider compound is usually referred to as al - Haram ash - Sharif (`` the Noble Sanctuary''), or the Temple Mount, the holiest site in Judaism.
Muslims believe that Muhammad was transported from the Sacred Mosque in Mecca to al - Aqsa during the Night Journey.
</item 1>

<item 2>
Air Defense Identification Zone (East China Sea)
The East China Sea Air Defense Identification Zone (abbreviated ADIZ) is an Air Defense Identification Zone covering most of the East China Sea where the
People's Republic of China announced that it was introducing new air traffic restrictions in November 2013. The area consists of the airspace from about, and
including, the Japanese controlled Senkaku Islands (which are known as the Diaoyu Islands in mainland China and are claimed by mainland China as well as Taiwan)
north to South Korean-claimed Socotra Rock (known as Suyan Jiao in China). About half of the area overlaps with a Japanese ADIZ, while also overlapping to a
small extent with the South Korean and Taiwanese ADIZ. When introduced the Chinese initiative was controversial as requirements were imposed that other
countries with air defense identification zones do not impose and it included contested maritime areas. Critics said the move escalated the Senkaku Islands
dispute between China and Japan.
</item 2>

<item 3>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 3>

<item 4>
Comoros
Sunni Islam is the dominant religion, representing as much as 99% of the population. A minority of the population of the Comoros, mostly immigrants from
metropolitan France, are Roman Catholic. Comoros is the only Muslim-majority country in Southern Africa and the second southernmost Muslim-majority territory
after the French territory of Mayotte.
</item 4>

<item 5>
History of Maryland
The recorded history of Maryland dates back to when Europeans began exploring the area, starting with the Italian / Venetian John Cabot (c. 1450 -- c. 1500),
exploring the coast of the continent of North America for England in 1498. The first European settlements were made in 1634, when the English arrived in
significant numbers and created a permanent colony. Maryland was notable for having been established with religious freedom for Roman Catholics. Like other
colonies of the Chesapeake Bay, its economy was based on tobacco as a commodity crop, cultivated primarily by African slave labor, although many young people
came from Britain as indentured servants in the early years.
</item 5>

<item 6>
Mosque of al-Zahir Baybars
The Mosque of al-Zahir Baybars is a mosque built in Cairo, Egypt by the Mamluk Sultan al-Zahir Baybars al-Bunduqdari (r. 1260-1277).
</item 6>

<item 7>
Hong Kong International Airport
Hong Kong International Airport (IATA: HKG, ICAO: VHHH) is the main airport in Hong Kong. It is located on the island of Chek Lap Kok, which largely comprises
land reclaimed for the construction of the airport itself. The airport is also colloquially known as Chek Lap Kok Airport (赤鱲角機場), to distinguish it from its
predecessor, the closed Kai Tak Airport.
</item 7>

<item 8>
Graz Airport
In early 21st century, the number of passengers exceeded the 750,000-mark and in 2004 was just below 900,000. This led to the final extension of the current
terminal building in 2003 and the construction of a second terminal in 2005.
</item 8>

<item 9>
Mumbai
The Chhatrapati Shivaji International Airport (formerly Sahar International Airport) is the main aviation hub in the city and the second busiest airport in
India in terms of passenger traffic. It handled 36.6 million passengers and 694,300 tonnes of cargo during FY 2014–2015. An upgrade plan was initiated in 2006,
targeted at increasing the capacity of the airport to handle up to 40 million passengers annually and the new terminal T2 was opened in February 2014.The
proposed Navi Mumbai International airport to be built in the Kopra-Panvel area has been sanctioned by the Indian Government and will help relieve the
increasing traffic burden on the existing airport.The Juhu Aerodrome was India's first airport, and now hosts the Bombay Flying Club and a heliport operated by
state-owned Pawan Hans.
</item 9>

<item 10>
2005 Amman bombings
The 2005 Amman bombings were a series of coordinated bomb attacks on three hotel lobbies in Amman, Jordan, on 9 November 2005. The explosions at the Grand Hyatt
Hotel, the Radisson SAS Hotel, and the Days Inn started at around 20:50 local time (18:50 UTC) at the Grand Hyatt. The three hotels are frequented by foreign
diplomats. The bomb at the Radisson SAS exploded in the Philadelphia Ballroom, where a Jordanian wedding hosting hundreds of guests was taking place. The
attacks killed 57 people and injured 115 others.
</item 10>

<item 11>
Ixtoc-Alfa
Ixtoc-Alfa is a counter-terrorism base created by the Mexican Navy for the purpose of preventing terrorist attacks on the country's Gulf of Mexico oilfields. It
was first opened on 22 December 2003.
</item 11>

<item 12>
Marquette–Joliet Bridge
The Marquette–Joliet Bridge is a bridge crossing the Mississippi River, connecting Marquette, Iowa and Prairie du Chien, Wisconsin. Local residents refer to the
bridge as the Prairie Bridge or the Marquette Bridge; both terms are used equally.
</item 12>

<item 13>
Smith Island, Maryland
Smith Island is an island on the Chesapeake Bay, on the border of Maryland and Virginia territorial waters in the United States.
</item 13>

<item 14>
Hong Kong Maritime Museum
Hong Kong Maritime Museum is a non-profit educational institution funded by the international shipping community and the government in Hong Kong. It is located
at Central Pier 8, Hong Kong. The museum was reopened to the public in February 2013.
</item 14>

<item 15>
Marira
Marira is a village in the rural areas of Shurugwi, Midlands Province, Zimbabwe, 25 km southeast of Shurugwi along the main road to Masvingo, Beit Bridge from
Gweru thereby linking it with main cities of Zimbabwe and other neighbouring countries in the region notably South Africa and Botswana. Of all the rural areas
in Shurugwi, this has been strategically located. The first people to stay here were settled by the white settlers from the British South Africa Company who
were coming from South Africa commonly known in the local language as "Majoni" after they were forcibly removed from their lands during the 19th century.
"Mujoni" was someone from Johannesburg which locally is shortened 'Joni' just like 'muzulu' for a Zulu speaking person, " for someone from Zambia etc. "Majoni"
when they are many.
</item 15>

<item 16>
Islamia College University
Haji Sahib of Turangzai, the most famous Pukhtun religious leader of the time was requested by Nawab Sir Sahibzada Abdul Qayyum to lay the foundation stone of
Islamia College. Haji Sahib agreed to the request, however, he had been declared a proclaimed offender by the British for his anti-British activities and his
entry was banned into British controlled territory. He was residing in tribal territory, which was outside British control, so Nawab Sahib prevailed upon Sir
George Roos - Keppel and the British to permit Haji Sahib to enter British controlled territory for one day so he could lay the foundation stone of Islamia
College. The British agreed to this request with the understanding that Haji Sahib would return to tribal territory once he had laid the foundation stone. Haji
Sahib was permitted to enter British controlled territory for the ceremony and spent the night in the 'Pokh' Mosque of Tehkal.
</item 16>

<item 17>
John Wayne Airport
All three terminals, A, B and C, are within the same Thomas F. Riley building and security screened passengers can move "airside" between all terminal areas.
Security screening lanes exist in all three terminals adjacent to check in. All security screening areas also have a "fast track" lane for first class and elite
frequent fliers along with full TSA Pre Check availability based on TSA defined schedules. Switching between terminals indoors before security "landside" is
also possible, the check in counter areas between all three terminals have connecting walkways to allow access between all terminals. Complimentary Wi-Fi is
provided in all three terminals.
</item 17>

<item 18>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 18>

<item 19>
Sevastopol International Airport
The airfield was first constructed in June 1941, during the third year of World War II. Initially it housed a military fighter aviation unit. Constructed
without a hardened runway, after the war the airfield received a concrete runway, but remained exclusively in use by the military. During the second half of the
1980s, after Mikhail Gorbachev came to power, the airfield was significantly increased and improved, as the airfield was to be used by him when travelling to
the presidential dacha on the southern coast of the Crimea, near the cape of Foros. Subsequently, it was also allowed to use the airfield for civilian purposes.
</item 19>

<item 20>
Dallas/Fort Worth International Airport
Dallas/Fort Worth International Airport (IATA: DFW, ICAO: KDFW, FAA LID: DFW) is the primary international airport serving the Dallas–Fort Worth metroplex area
in the U.S. state of Texas.
</item 20>

<item 21>
Tsili Tsili Airfield
Tsili Tsili (Tsile-Tsile) Airfield is a former World War II airfield in Morobe Province, Papua New Guinea. The airfield was abandoned after the war and today
has almost totally returned to its natural state.
</item 21>

<item 22>
Cochin International Airport
With over 2 million sq ft in area, the airport's Terminal 3 is India's fourth largest terminal. On 18 August 2015, Cochin International Airport became the
world's first fully solar powered airport with the inauguration of a dedicated solar plant.
</item 22>

<item 23>
Norfolk Island
Sixty-two percent of islanders are Christians. After the death of the first chaplain Rev G. H. Nobbs in 1884, a Methodist church was formed and in 1891 a
Seventh-day Adventist congregation led by one of Nobbs' sons. Some unhappiness with G. H. Nobbs, the more organised and formal ritual of the Church of England
service arising from the influence of the Melanesian Mission, decline in spirituality, the influence of visiting American whalers, literature sent by Christians
overseas impressed by the Pitcairn story, and the adoption of Seventh-day Adventism by the descendants of the mutineers still on Pitcairn, all contributed to
these developments. The Roman Catholic Church began work in 1957 and in the late 1990s a group left the former Methodist (then Uniting Church) and formed a
charismatic fellowship. In 2011, 34 percent of the ordinary residents identified as Anglican, 13 percent as Uniting Church, 12 percent as Roman Catholic and
three percent as Seventh-day Adventist. Nine percent were from other religions. Twenty four percent had no religion, and seven percent did not indicate a
religion.
</item 23>

<item 24>
Marshall Islands
Legislative power lies with the Nitijela. The upper house of Parliament, called the Council of Iroij, is an advisory body comprising twelve tribal chiefs. The
executive branch consists of the President and the Presidential Cabinet, which consists of ten ministers appointed by the President with the approval of the
Nitijela. The twenty-four electoral districts into which the country is divided correspond to the inhabited islands and atolls. There are currently four
political parties in the Marshall Islands: Aelon̄ Kein Ad (AKA), United People's Party (UPP), Kien Eo Am (KEA) and United Democratic Party (UDP). Rule is shared
by the AKA and the UDP. The following senators are in the legislative body:
</item 24>

<item 25>
Amílcar Cabral International Airport
Amílcar Cabral International Airport , also known as Sal International Airport, is the main international airport of Cabo Verde. The airport is named after the
revolutionary leader Amílcar Cabral. It is located two km west-southwest from Espargos on Sal Island. Sal was the main hub for the national airline, TACV; now
it serves as a base for carrier Cabo Verde Express. This airport was also one of NASA's locations for a facility to handle the Space Shuttle after reentering
from orbit.
</item 25>

<item 26>
Gamla stan metro station
Gamla stan metro station is a station of the Stockholm metro, located in the district of Gamla stan. It is served by the Red and the Green lines. The station
was opened on 24 November 1957 as part of the connection between Slussen and Hötorget which thereby connected east and west parts of the green line. On 5 April
1964, the first stretch of the Red line, between T-Centralen and Fruängen, was opened.
</item 26>

<item 27>
Mosaic
Some of the best examples of later Islamic mosaics were produced in Moorish Spain. The golden mosaics in the mihrab and the central dome of the Great Mosque in
Corduba have a decidedly Byzantine character. They were made between 965 and 970 by local craftsmen, supervised by a master mosaicist from Constantinople, who
was sent by the Byzantine Emperor to the Umayyad Caliph of Spain. The decoration is composed of colorful floral arabesques and wide bands of Arab calligraphy.
The mosaics were purported to evoke the glamour of the Great Mosque in Damascus, which was lost for the Umayyad family.
</item 27>

<item 28>
Eric Marcus Municipal Airport
Eric Marcus Municipal Airport is a county-owned, public-use airport in Pima County, Arizona, United States. It is located north of the central business district
of Ajo and is about southwest of Phoenix. The airport was renamed on February 11, 2006; it was formerly known as Ajo Municipal Airport.
</item 28>

<item 29>
Adhai Din Ka Jhonpra
The original building was partially destroyed and converted into a mosque by Qutb - ud - Din - Aibak of Delhi in the late 12th century. According to a local
legend, after defeating Vigraharaja's nephew Prithviraja III in the Second Battle of Tarain, Muhammad Ghori passed through Ajmer. There, he saw the magnificent
temples, and ordered his slave general Qutb - ud - Din - Aibak to destroy them, and construct a mosque -- all within 60 hours (that is, ​ 2 ⁄ days). The
artisans could not build a complete mosque in 60 hours time, but constructed a brick screen wall where Ghori could offer prayers. By the end of the century, a
complete mosque was built.
</item 29>

<item 30>
List of airports in Nigeria
Nigeria has 30 airports and 26 of the airports are operated by the Federal Airports Authority of Nigeria (FAAN), five of which are functional international
airports. It also has a state owned airport located in Akwa Ibom State. In addition, there are airstrips or airfields scattered around the country, built mainly
by the Nigerian Air Force and multinational oil companies.
</item 30>

<item 31>
Dubai International Airport
Dubai International Airport has three terminals. Terminal 1 has one concourse (concourse D), Terminal 2 is set apart from the other two main buildings and
Terminal 3 is divided into Concourse A, B, and C. The cargo terminal is capable of handling 3 million tonnes of cargo annually and a general aviation terminal
(GAT) is close by.
</item 31>

<item 32>
Central Wisconsin Airport
Central Wisconsin Airport , referred to as "C-Way", is a public airport located southeast of the central business district of Mosinee, in Marathon County,
Wisconsin, United States. It is owned by Marathon County and Portage County. It is included in the Federal Aviation Administration (FAA) National Plan of
Integrated Airport Systems for 2019–2023, in which it is categorized as a non-hub primary commercial service facility. It is the fifth busiest of eight
commercial airports in Wisconsin in terms of passengers served.
</item 32>

<item 33>
Embassy of the Philippines, Bandar Seri Begawan
The Embassy of the Philippines in Bandar Seri Begawan is the diplomatic mission of the Republic of the Philippines to the Sultanate of Brunei. Opened in 1984
after Brunei gained independence from the United Kingdom, it is currently located in the Diplomatic Enclave of Bandar Seri Begawan, behind the offices of the
country's Ministry of Culture, Youth and Sports.
</item 33>

<item 34>
Casa Verona's Mosque
Casa Verona's Mosque is a mosque in the Muthialpet area of Georgetown in Chennai, India. It is one of the oldest mosques in the city and was constructed by Casa
Verona, a "dubash" of the British East India Company.
</item 34>

<item 35>
Murrah River
Formed by the confluence of the Mumbulla Creek and Dry River, approximately southeast by south of Quaama, the Murrah River flows generally east, before flowing
into Murrah Lagoon and reaching its mouth into the Tasman Sea of the South Pacific Ocean north of Murrah Beach. The length of the course of the river varies
between and .
</item 35>

<item 36>
Melbourne
Melbourne has four airports. Melbourne Airport, at Tullamarine, is the city's main international and domestic gateway and second busiest in Australia. The
airport is home base for passenger airlines Jetstar Airways and Tiger Airways Australia and cargo airlines Australian air Express and Toll Priority; and is a
major hub for Qantas and Virgin Australia. Avalon Airport, located between Melbourne and Geelong, is a secondary hub of Jetstar. It is also used as a freight
and maintenance facility. Buses and taxis are the only forms of public transport to and from the city's main airports. Air Ambulance facilities are available
for domestic and international transportation of patients. Melbourne also has a significant general aviation airport, Moorabbin Airport in the city's south east
that also handles a small number of passenger flights. Essendon Airport, which was once the city's main airport also handles passenger flights, general aviation
and some cargo flights.
</item 36>

<item 37>
Freeflight International Airport
Freeflight International Airport, also known as Dyess Army Airfield, is a military airbase at Roi-Namur on Kwajalein Atoll, Marshall Islands. It is owned by the
United States Army. This airport is assigned the location identifier ROI by the FAA, but has received no designation by the IATA.
</item 37>

<item 38>
John Anderson Lodge
The John Anderson Lodge is an historic site in Ormond Beach, Florida, United States, built for Ormond Beach promoter John Anderson (1853–1911). It is located at
71 Orchard Lane. On September 6, 1989, it was added to the U.S. National Register of Historic Places.
</item 38>

<item 39>
Guam
The Northern Mariana Islands had become a Japanese protectorate before the war. It was the Chamorros from the Northern Marianas who were brought to Guam to
serve as interpreters and in other capacities for the occupying Japanese force. The Guamanian Chamorros were treated as an occupied enemy by the Japanese
military. After the war, this would cause resentment between the Guamanian Chamorros and the Chamorros of the Northern Marianas. Guam's Chamorros believed their
northern brethren should have been compassionate towards them, whereas having been occupied for over 30 years, the Northern Mariana Chamorros were loyal to
Japan.
</item 39>

<item 40>
Naval Auxiliary Landing Field San Clemente Island
Naval Auxiliary Landing Field (NALF) San Clemente Island , also known as Frederick Sherman Field, is a military airport located on San Clemente Island, in Los
Angeles County, California, USA. It has been owned by the United States Navy since 1937, but came into its current importance during the past decade. It is the
Navy's only remaining live fire range. San Clemente is the southernmost Channel Island, covering 57 square miles (150 km²). The island is approximately 21 nmi
(39 km) long and is 4.5 nmi (8 km) across at its widest point. It lies 55 nmi (102 km) south of Long Beach and 68 nmi (130 km) west of San Diego, California.
</item 40>

<item 41>
September 11 attacks
At 9:42 am, the Federal Aviation Administration (FAA) grounded all civilian aircraft within the continental U.S., and civilian aircraft already in flight were
told to land immediately. All international civilian aircraft were either turned back or redirected to airports in Canada or Mexico, and were banned from
landing on United States territory for three days. The attacks created widespread confusion among news organizations and air traffic controllers. Among the
unconfirmed and often contradictory news reports aired throughout the day, one of the most prevalent said a car bomb had been detonated at the U.S. State
Department's headquarters in Washington, D.C. Another jet—Delta Air Lines Flight 1989—was suspected of having been hijacked, but the aircraft responded to
controllers and landed safely in Cleveland, Ohio.In an April 2002 interview, Khalid Sheikh Mohammed and Ramzi bin al-Shibh, who are believed to have organized
the attacks, said Flight 93's intended target was the United States Capitol, not the White House.
</item 41>

<item 42>
Portimão Airport
Portimão Airport is a small airport in "Montes de Alvor", near the city of Portimão in Algarve, Portugal. The airport has one single short asphalt runway in the
11/29 direction and is mainly used by general aviation, with parachuting being common from the airfield.
</item 42>

<item 43>
JAXA
On 1 October 2003, three organizations were merged to form the new JAXA: Japan's Institute of Space and Astronautical Science (ISAS), the National Aerospace
Laboratory of Japan (NAL), and National Space Development Agency of Japan (NASDA). JAXA was formed as an Independent Administrative Institution administered by
the Ministry of Education, Culture, Sports, Science and Technology (MEXT) and the Ministry of Internal Affairs and Communications (MIC).Before the merger, ISAS
was responsible for space and planetary research, while NAL was focused on aviation research. NASDA, which was founded on 1 October 1969, had developed rockets,
satellites, and also built the Japanese Experiment Module. The old NASDA headquarters were located at the current site of the Tanegashima Space Center, on
Tanegashima Island, 115 kilometers south of Kyūshū. NASDA also trained Japanese astronauts, who flew with the US Space Shuttles.The Basic Space Law was passed
in 2008, and the jurisdictional authority of JAXA moved from MEXT to the Strategic Headquarters for Space Development (SHSD) in the Cabinet, led by the Prime
Minister.
</item 43>

<item 44>
Arik Air
Arik Air is a Nigerian airline operating mainly from two hubs at Murtala Muhammed International Airport near Lagos and Nnamdi Azikiwe International Airport in
Abuja. Arik Air's head office is the "Arik Air Aviation Center" on the grounds of Murtala Muhammed International Airport in Ikeja. Arik Air serves a network of
regional and mid-haul destinations within Africa.
</item 44>

<item 45>
Charlotte Douglas International Airport
Charlotte Douglas International Airport (IATA: CLT, ICAO: KCLT, FAA LID: CLT) is a joint civil - military public international airport located in Charlotte,
North Carolina, United States. Established in 1935 as Charlotte Municipal Airport, in 1954 the airport was renamed Douglas Municipal Airport after former
Charlotte mayor Ben Elbert Douglas Sr., who had overseen the airport's construction. The airport gained its current name in 1982 and, as of September 2017, it
is the second largest hub for American Airlines after Dallas / Fort Worth International Airport, with service to 161 domestic and international destinations. As
of 2016 it was the 11th busiest airport in the United States, ranked by passenger traffic and 6th by aircraft movements. It was also the 7th busiest airport in
the world ranked by aircraft movements However, Charlotte is the largest airport in the United States without any nonstop service to Asia, and it only ranks
19th by international passenger traffic. The airport serves as a major gateway to the Caribbean Islands. CLT covers 5,558 acres (2,249 ha) of land.
</item 45>

<item 46>
Zhejiang
Islam arrived 1,400 years ago in Zhejiang. Today Islam is practiced by a small number of people including virtually all the Hui Chinese living in Zhejiang.
Another religion present in the province is She shamanism (practiced by She ethnic minority).
</item 46>

<item 47>
Communications in Somalia
There are a number of radio news agencies based in Somalia. Established during the colonial period, Radio Mogadishu initially broadcast news items in both
Somali and Italian. The station was modernized with Russian assistance following independence in 1960, and began offering home service in Somali, Amharic and
Oromo. After closing down operations in the early 1990s due to the civil war, the station was officially re-opened in the early 2000s by the Transitional
National Government. In the late 2000s, Radio Mogadishu also launched a complementary website of the same name, with news items in Somali, Arabic and English.
</item 47>

<item 48>
Islamia College University
At the foundation stone laying ceremony, Sir Roos Keppel and other British officials were present, so Haji Sahib hid his face in his sheet (Chadar) from them
and was led by Sheikh Muhammad Ibrahim to the place where he was to lay the foundation stone. After laying the stone Haji Sahib went to Tehkal and then returned
to the tribal territory.
</item 48>

<item 49>
Eastar Jet
Eastar Jet (ESR) () is a low-cost airline with its headquarters in Banghwa-dong, Gangseo-gu, Seoul, South Korea. On January 7, 2009, Eastar Jet made its maiden
flight from Gimpo International Airport to Jeju International Airport. Now, the airline operates a scheduled passenger network to 14 destinations in eight
countries. Its main base is Gimpo International Airport, with a hub at Jeju International Airport.
</item 49>

<item 50>
Zubarah
Zubarah (), also referred to as Al Zubarah or Az Zubarah, is a ruined and ancient fort located on the north western coast of the Qatar peninsula in the Al
Shamal municipality, about 105 km from the Qatari capital of Doha. It was founded by Shaikh Muhammed bin Khalifa, the founder father of Al Khalifa royal family
of Bahrain, the main and principal Utub tribe in the first half of the eighteenth century. It was designated a UNESCO World Heritage Site in 2013.
</item 50>

<item 51>
T. F. Green Airport
T.F. Green International Airport (officially Theodore Francis Green Memorial State Airport) (IATA: PVD, ICAO: KPVD, FAA LID: PVD) is a public international
airport in Warwick, six miles (10 km) south of Providence, in Kent County, Rhode Island, United States. Opened in 1931, the airport was named for former Rhode
Island governor and longtime senator Theodore F. Green. Rebuilt in 1996, the renovated main terminal was named for former Rhode Island governor Bruce Sundlun.
It was the first state - owned airport in the United States.
</item 51>

<item 52>
Al-Aqsa Mosque
Islamic tradition holds that Muhammad led prayers towards this site until the seventeenth month after the emigration, when God directed him to turn towards the
Kaaba.
</item 52>

<item 53>
Shiraz International Airport
Shiraz Shahid Dastgheib International Airport () is an international airport located in Shiraz, Iran that is the main international airport of Fars province and
southern region of Iran.
</item 53>

<item 54>
Milingimbi Airport
Milingimbi Airport is an airport located east northeast of Milingimbi on Milingimbi Island, Northern Territory in Australia. The airport received funding for
security upgrades in 2006.
</item 54>

<item 55>
Norfolk Island
Twenty four percent had no religion, and seven percent did not indicate a religion. Typical ordinary congregations in any church do not exceed 30 local
residents as of 2010[update]. The three older denominations have good facilities. Ministers are usually short-term visitors.
</item 55>

<item 56>
Battle of Iwo Jima
The Battle of Iwo Jima (19 February – 26 March 1945) was a major battle in which the United States Marine Corps and Navy landed on and eventually captured the
island of Iwo Jima from the Imperial Japanese Army (IJA) during World War II. The American invasion, designated Operation Detachment, had the goal of capturing
the entire island, including the three Japanese-controlled airfields (including the South Field and the Central Field), to provide a staging area for attacks on
the Japanese main islands. This five-week battle comprised some of the fiercest and bloodiest fighting of the Pacific War of World War II.
</item 56>

<item 57>
Marichjhanpi
Marichjhanpi is an island set in the mangrove forests of the Sundarbans in West Bengal, India. It is mostly remembered today for the incident in 1979 when the
newly elected Communist Party of India (Marxist) government of West Bengal forcibly evicted thousands of Bengali refugees who had settled on the island. The
government's actions resulted in the deaths of many refugees; although the exact number is unknown, researchers believe that at least several hundred people
died from police brutality, disease and starvation. The Marichjhanpi massacre forms the backdrop of Amitav Ghosh's novel, "The Hungry Tide."
</item 57>

<item 58>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
</item 58>

<item 59>
Seoul
Incheon International Airport, opened in March 2001 in Yeongjong island, is now responsible for major international flights. Incheon International Airport is
Asia's eighth busiest airport in terms of passengers, the world's fourth busiest airport by cargo traffic, and the world's eighth busiest airport in terms of
international passengers in 2014. In 2016, 57,765,397 passengers used the airport.
</item 59>

<item 60>
Tuvalu
A Naval Construction Battalion (Seabees) built a sea plane ramp on the lagoon side of Fongafale islet for seaplane operations by both short and long range
seaplanes and a compacted coral runway was also constructed on Fongafale, with runways also constructed to create Nanumea Airfield and Nukufetau Airfield. USN
Patrol Torpedo Boats (PTs) were based at Funafuti from 2 November 1942 to 11 May 1944.
</item 60>

<item 61>
Temples of modern India
Temples of modern India was a term coined by India's first Prime Minister Jawahar Lal Nehru while inaugurating Bhakra Nangal Dam to describe scientific research
institutes, steel plants, power plants, dams being launched in India after independence to jumpstart scientific and industrial progress. Dams are known as
temples of modern India. These projects were part of his vision of development of modern India with a mix of heavy industries and scientific research
institutes.
</item 61>

<item 62>
Dome of the Rock
It was initially completed in 691 CE at the order of Umayyad Caliph Abd al - Malik during the Second Fitna, built on the site of the Roman temple of Jupiter
Capitolinus, which had in turn been built on the site of the Second Jewish Temple, destroyed during the Roman Siege of Jerusalem in 70 CE. The original dome
collapsed in 1015 and was rebuilt in 1022 -- 23. The Dome of the Rock is in its core one of the oldest extant works of Islamic architecture.
</item 62>

<item 63>
Battle of Iwo Jima
The Battle of Iwo Jima (19 February -- 26 March 1945) was a major battle in which the United States Marine Corps landed on and eventually captured the island of
Iwo Jima from the Imperial Japanese Army (IJA) during World War II. The American invasion, designated Operation Detachment, had the goal of capturing the entire
island, including the three Japanese - controlled airfields (including the South Field and the Central Field), to provide a staging area for attacks on the
Japanese main islands. This five - week battle comprised some of the fiercest and bloodiest fighting of the Pacific War of World War II.
</item 63>

<item 64>
Paamiut Airport
Paamiut Airport () is an airport located northeast of Paamiut, a town in the Sermersooq municipality in southwestern Greenland. It was built in 2007, replacing
the old heliport. It is the only airport between Nuuk and Narsarsuaq capable of serving STOL aircraft of Air Greenland.
</item 64>

<item 65>
Marathon County Historical Museum
The Marathon County Historical Museum is museum located in Wausau, Marathon County, Wisconsin, United States. It is located in the Cyrus Carpenter Yawkey House,
a house listed on the National Register of Historic Places in 1974. The house is a significant example of Classical Revival architecture.
</item 65>

<item 66>
Battle of Iwo Jima
The Battle of Iwo Jima (19 February -- 26 March 1945) was a major battle in which the United States Marine Corps landed on and eventually captured the island of
Iwo Jima from the Imperial Japanese Army during World War II. The American invasion, designated Operation Detachment, had the goal of capturing the entire
island, including the three Japanese - controlled airfields (including the South Field and the Central Field), to provide a staging area for attacks on the
Japanese main islands. This five - week battle comprised some of the fiercest and bloodiest fighting of the Pacific War of World War II.
</item 66>

<item 67>
Airport
At all airports the use of a traffic pattern (often called a traffic circuit outside the U.S.) is possible. They may help to assure smooth traffic flow between
departing and arriving aircraft. There is no technical need within modern aviation for performing this pattern, provided there is no queue. And due to the
so-called SLOT-times, the overall traffic planning tend to assure landing queues are avoided. If for instance an aircraft approaches runway 17 (which has a
heading of approx. 170 degrees) from the north (coming from 360/0 degrees heading towards 180 degrees), the aircraft will land as fast as possible by just
turning 10 degrees and follow the glidepath, without orbit the runway for visual reasons, whenever this is possible. For smaller piston engined airplanes at
smaller airfields without ILS equipment, things are very differently though.
</item 67>

<item 68>
Poplar Beach Resort Water Aerodrome
Poplar Beach Resort Water Aerodrome, , was located adjacent to Poplar Beach, British Columbia, Canada. The airport was listed as abandoned in the 15 March 2007
Canada Flight Supplement.
</item 68>

<item 69>
Siaogang District
Siaogang District () is the southernmost district of Kaohsiung City in southern Taiwan. The second largest airport in Taiwan, Kaohsiung International Airport,
is located here.
</item 69>

<item 70>
Indira Gandhi International Airport
Terminal 1A was built in the late 1980s to cater to Indian Airlines. It had to be refurbished after a fire gutted the interiors and DIAL significantly upgraded
the terminal. It was used by Air India for its airbus operations until it shifted to the new Terminal 3 on 11 November 2010. The terminal is now closed and is
expected to be torn down on the completion of newer terminals.
</item 70>

<item 71>
Calicut International Airport
Calicut International Airport , also known as Karipur Airport, is an international airport serving the cities of Kozhikode and Malappuram in Kerala, India. The
airport opened on 13 April 1988. It is located in Karipur, about from Kozhikode and from Malappuram. The airport serves as an operating base for Air India
Express. It was the twelfth-busiest airport in India in terms of overall passenger traffic. It is the third-busiest airport in Kerala after Kochi and
Thiruvananthapuram. It was given international airport status on 2 February 2006.
</item 71>

<item 72>
Sheikh Mukhtar Mohamed Hussein
Sheikh Mukhtar Mohamed Hussein (, ‎; 1912 – June 12, 2012) was the speaker of the Somali parliament, and briefly an interim President of Somalia in 1969.
</item 72>

<item 73>
Veterans Memorial Soccer Complex
Hoops Family Field at Veterans Memorial Soccer Complex is a 1,006-capacity soccer-specific stadium in Huntington, West Virginia where it is the home of Marshall
University's men and women soccer teams. It was built on the former site of the Veterans Memorial Fieldhouse, which was demolished in order to build the
stadium. An inaugural double-header took place on August 23, 2013. The men's team held a scrimmage against Marshall alumni from past years resulting in a 2–0
victory. The women's team faced the Campbell University Fighting Camels and won 3–0.
</item 73>

<item 74>
Kuala Lumpur International Airport
Kuala Lumpur International Airport (KLIA) (Malay: Lapangan Terbang Antarabangsa Kuala Lumpur) (IATA: KUL, ICAO: WMKK) is Malaysia's main international airport
and one of the major airports in South East Asia. It is located in Sepang district of Selangor, approximately 45 kilometres (28 mi) south of Kuala Lumpur city
centre and serves the Greater Klang Valley conurbation.
</item 74>

<item 75>
Troll Airfield
Troll Airfield is an airstrip located from the research station Troll in Princess Martha Coast in Queen Maud Land, Antarctica. Owned and operated by the
Norwegian Polar Institute, it consists of a runway on glacial blue ice on the Antarctic ice sheet. The airport is located at above mean sea level and is from
the coast.
</item 75>

<item 76>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 76>

<item 77>
Incheon International Airport
The airport opened for business in early 2001 to replace the older Gimpo International Airport, which now serves mostly domestic destinations plus shuttle
flights to alternate airports in China, Japan, and Taiwan.
</item 77>

<item 78>
Mohammed V International Airport
Mohammed V International Airport (; , ; Berber: ⴰⵣⴰⴳⵯⵣ ⴰⴳⵔⵖⵍⴰⵏ ⵎⵓⵃⵎⵎⴷ ⵡⵙ5; ) is an international airport serving Casablanca, Morocco. Located in Nouaceur
Province, it is operated by ONDA (). With just under 8 million passengers passing through the airport in 2014, it was the busiest airport in Morocco and the
fourth busiest in Africa. In August 2014, ONDA reported a year-on-year increase of 7.28% passenger traffic, to 918,238. The airport serves as hub for Royal Air
Maroc, Jetairfly, Air Arabia Maroc and RAM Express. It is named after King Mohammed V of Morocco.
</item 78>

<item 79>
Guam
Guam (i/ˈɡwɑːm/ or /ˈɡwɒm/; Chamorro: Guåhån;[needs IPA] formally the Territory of Guam) is an unincorporated and organized territory of the United States.
Located in the northwestern Pacific Ocean, Guam is one of five American territories with an established civilian government. The capital city is Hagåtña, and
the most populous city is Dededo. In 2015, 161,785 people resided on Guam. Guamanians are American citizens by birth. Guam has an area of 544 km2 (210 sq mi)
and a density of 297/km² (770/sq mi). It is the largest and southernmost of the Mariana Islands, and the largest island in Micronesia. Among its municipalities,
Mongmong-Toto-Maite has the highest density at 1,425/km² (3,691/sq mi), whereas Inarajan and Umatac have the lowest density at 47/km² (119/sq mi). The highest
point is Mount Lamlam at 406 meters (1,332 ft) above sea level.
</item 79>

<item 80>
Sultan Ahmed Mosque
The Sultan Ahmed Mosque or Sultan Ahmet Mosque (Turkish: Sultan Ahmet Camii) is a historic mosque located in Istanbul, Turkey. A popular tourist site, the
Sultan Ahmed Mosque continues to function as a mosque today; men still kneel in prayer on the mosque's lush red carpet after the call to prayer. The Blue
Mosque, as it is popularly known, was constructed between 1609 and 1616 during the rule of Ahmed I. Its Külliye contains Ahmed's tomb, a madrasah and a hospice.
Hand - painted blue tiles adorn the mosque's interior walls, and at night the mosque is bathed in blue as lights frame the mosque's five main domes, six
minarets and eight secondary domes. It sits next to the Hagia Sophia, another popular tourist site.
</item 80>

<item 81>
Miami
Construction is currently underway on the Miami Intermodal Center and Miami Central Station, a massive transportation hub servicing Metrorail, Amtrak, Tri-Rail,
Metrobus, Greyhound Lines, taxis, rental cars, MIA Mover, private automobiles, bicycles and pedestrians adjacent to Miami International Airport. Completion of
the Miami Intermodal Center is expected to be completed by winter 2011, and will serve over 150,000 commuters and travelers in the Miami area. Phase I of Miami
Central Station is scheduled to begin service in the spring of 2012, and Phase II in 2013.
</item 81>

<item 82>
Halifax International Airport Authority
The Halifax International Airport Authority (HIAA) is a Canadian airport authority charged with operating Halifax Stanfield International Airport on behalf of
Transport Canada.
</item 82>

<item 83>
Pacific War
It is generally considered that the Pacific War began on 7/8 December 1941, on which date Japan invaded Thailand and attacked the British possessions of Malaya,
Singapore, and Hong Kong as well as the United States military bases in Hawaii, Wake Island, Guam and the Philippines. Some historians contend that the conflict
in Asia can be dated back to 7 July 1937 with the beginning of the Second Sino-Japanese War between the Empire of Japan and the Republic of China, or possibly
19 September 1931, beginning with the Japanese invasion of Manchuria. However, it is more widely accepted that the Pacific War itself started in early December
1941, with the Sino-Japanese War then becoming part of it as a theater of the greater World War II.[nb 9]
</item 83>

<item 84>
Marshall Islands International Airport
Marshall Islands International Airport , also known as Amata Kabua International Airport, is located in the western part of Rairok on the south side of Majuro
Atoll, the capital of the Republic of the Marshall Islands. The airport was built during World War II (1943) on Anenelibw and Lokojbar islets. It replaced
Majuro Airfield, a coral-surfaced airstrip at Delap Island near the eastern end of Majuro Atoll that had been originally constructed by Japanese occupation
forces in 1942.
</item 84>

<item 85>
The World (archipelago)
The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a
world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from
Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was
originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist
companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
</item 85>

<item 86>
Yaruba dynasty
The Yaruba dynasty () (also spelled Ya'Aruba or Ya'arubi) were rulers of Oman between 1624 and 1742, holding the title of Imam. They expelled the Portuguese
from coastal strongholds in Muscat and united the country. They improved agriculture, expanded trade and built up Oman into a major maritime power. Their forces
expelled the Portuguese from East Africa north of Mozambique and established long-lasting settlements on Zanzibar, Mombasa and other parts of the coast. The
dynasty lost power during a succession struggle that started in 1712 and fell after a prolonged period of civil war.
</item 86>

<item 87>
Houston
The second-largest commercial airport is William P. Hobby Airport (named Houston International Airport until 1967) which operates primarily short- to
medium-haul domestic flights. However, in 2015 Southwest Airlines launched service from a new international terminal at Hobby airport to several destinations in
Mexico, Central America, and the Caribbean. These were the first international flights flown from Hobby since 1969. Houston's aviation history is showcased in
the 1940 Air Terminal Museum located in the old terminal building on the west side of the airport. Hobby Airport has been recognized with two awards for being
one of the top five performing airports in the world and for customer service by Airports Council International.
</item 87>

<item 88>
Jidda Island
Jidda Islands () are a group of 3 small uninhabited islets in Bahrain. It lies to the west of Bahrain Island and just north of Umm an Nasan in Persian Gulf.
They lie west of the capital, Manama, on Bahrain Island.
</item 88>

<item 89>
Muhammad's first revelation
Muhammad's first revelation was an event described in Islam as taking place in 610 AD, during which the Islamic prophet, Muhammad was visited by the archangel
Jibrīl, who revealed to him the beginnings of what would later become the Quran. The event took place in a cave called Hira, located on the mountain Jabal an -
Nour, near Mecca.
</item 89>

<item 90>
Ofu Airport
Ofu Airport is a public airport located one mile (2 km) southeast of the village of Ofu on the island of Ofu in American Samoa, an unincorporated territory of
the United States. This airport is publicly owned by Government of American Samoa.
</item 90>

<item 91>
Franklin County Regional Airport
Franklin County Regional Airport , formerly known as Chambersburg Municipal Airport, is a general aviation airport located three miles (5 km) north of the
Borough of Chambersburg, in Franklin County, Pennsylvania, USA. The airport is situated approximately 45 miles southwest of Harrisburg.
</item 91>

<item 92>
Kashi Vishwanath Temple
The temple has been referred to in Hindu scriptures for a very long time as a central part of worship in the Shaiva philosophy. It has been destroyed and
re-constructed a number of times in history. The last structure was demolished by Aurangzeb, the sixth Mughal emperor who constructed the Gyanvapi Mosque on its
site. The current structure was built on an adjacent site by the Maratha ruler, Ahilya Bai Holkar of Indore in 1780.
</item 92>

<item 93>
Kempegowda International Airport
Kempegowda International Airport (IATA: BLR, ICAO: VOBL) is an international airport serving Bangalore, the capital of the Indian state of Karnataka. Spread
over 4,000 acres (1,600 ha), it is located about 40 kilometres (25 mi) north of the city near the village of Devanahalli. It is owned and operated by Bangalore
International Airport Limited (BIAL), a public -- private consortium. The airport opened in May 2008 as an alternative to increased congestion at HAL Airport,
the original primary commercial airport serving the city. It is named after Kempe Gowda I, the founder of Bangalore. Kempegowda International Airport became
Karnataka's first fully solar powered airport developed by CleanMax Solar.
</item 93>

<item 94>
Daraga Church
Nuestra Señora de la Porteria Parish Church (also "Our Lady of the Gate Parish Church"), commonly known as Daraga Church, is a Roman Catholic Church in the
municipality of Daraga, Albay, Philippines under the jurisdiction of the Roman Catholic Diocese of Legazpi. The church was built by the Franciscans in 1772
under the patronage of the Our Lady of the Gate. Certain church sections were declared as a National Cultural Treasure of the Philippines in 2007.
</item 94>

<item 95>
Marshall Islands
Major religious groups in the Republic of the Marshall Islands include the United Church of Christ (formerly Congregational), with 51.5% of the population; the
Assemblies of God, 24.2%; the Roman Catholic Church, 8.4%; and The Church of Jesus Christ of Latter-day Saints (Mormons), 8.3%; Also represented are Bukot Nan
Jesus (also known as Assembly of God Part Two), 2.2%; Baptist, 1.0%; Seventh-day Adventists, 0.9%; Full Gospel, 0.7%; and the Baha'i Faith, 0.6%; Persons
without any religious affiliation account for a very small percentage of the population. There is also a small community of Ahmadiyya Muslims based in Majuro,
with the first mosque opening in the capital in September 2012.
</item 95>

<item 96>
USS Jarvis (DD-799)
Clearing Norfolk 5 January 1955, Jarvis sailed to the West Coast, arriving Long Beach 26 January. After training off the California Coast, she departed 21 April
on the first of five post-Korean War deployments to the Far East. As a unit of the powerful and versatile 7th Fleet, she ranged the Western Pacific from Japan
to the Philippines, ever alert to insure peace in the unsettled Far East. While on her 1955 deployment to the Far East, she supported the evacuation of
thousands of refugees from North to South Vietnam during Operation Passage to Freedom. During all her deployments she conducted patrols in the Formosa Strait to
help stabilize the Nationalist-Communist struggle and prevent the invasion of Formosa from the mainland. In 1958 she provided valuable assistance for the
Chinese Nationalists during the threatened Communist invasion of Quemoy and Matsu.
</item 96>

<item 97>
Tinson Pen Aerodrome
Tinson Pen Aerodrome in Kingston, Jamaica is the largest of Jamaica's three domestic airports. It is located on Marcus Garvey Drive, a major highway that links
Kingston to the nearby residential community of Portmore. The airport is also located near the Kingston Free Zone, a transshipment port. The airport caters
mainly to business travellers. The airport also provides a vital commercial link between the cities of Kingston and Montego Bay.
</item 97>

<item 98>
Tuvalu
During the Pacific War Funafuti was used as a base to prepare for the subsequent seaborn attacks on the Gilbert Islands (Kiribati) that were occupied by
Japanese forces. The United States Marine Corps landed on Funafuti on 2 October 1942 and on Nanumea and Nukufetau in August 1943. The Japanese had already
occupied Tarawa and other islands in what is now Kiribati, but were delayed by the losses at the Battle of the Coral Sea. The islanders assisted the American
forces to build airfields on Funafuti, Nanumea and Nukufetau and to unload supplies from ships. On Funafuti the islanders shifted to the smaller islets so as to
allow the American forces to build the airfield and to build naval bases and port facilities on Fongafale.
</item 98>

<item 99>
Guam
An infestation of the coconut rhinoceros beetle (CRB), Oryctes rhinoceros, was detected on Guam on September 12, 2007. CRB is not known to occur in the United
States except in American Samoa. Delimiting surveys performed September 13–25, 2007 indicated that the infestation was limited to Tumon Bay and Faifai Beach, an
area of approximately 900 acres (3.6 km2). Guam Department of Agriculture (GDA) placed quarantine on all properties within the Tumon area on October 5 and later
expanded the quarantine to about 2,500 acres (10 km2) on October 25; approximately 0.5 miles (800 m) radius in all directions from all known locations of CRB
infestation. CRB is native to Southern Asia and distributed throughout Asia and the Western Pacific including Sri Lanka, Upolu, Samoa, American Samoa, Palau,
New Britain, West Irian, New Ireland, Pak Island and Manus Island (New Guinea), Fiji, Cocos (Keeling) Islands, Mauritius, and Reunion.
</item 99>

<item 100>
Norfolk Island
nf
</item 100>
=== END ITEM id=6b98d0320fb824bc ===
