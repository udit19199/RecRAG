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

=== ITEM id=40e838d1fe95e15e ===
Gold sentences and facts:
Sentence 0: Cape Verde ( (listen)) or Cabo Verde ( (listen), ) (Portuguese: Cabo Verde, pronounced [ˈkabu ˈveɾdɨ]), officially the Republic of Cabo Verde, is an island country spanning an archipelago of 10 volcanic islands in the central Atlantic Ocean. It forms part of the Macaronesia ecoregion, along with the Azores, Canary Islands, Madeira, and the Savage Isles. In ancient times these islands were referred to as "the Islands of the Blessed" or the "Fortunate Isles". Located 570 kilometres (350 mi) west of the Cape Verde Peninsula off the coast of Northwest Africa, the islands cover a combined area of slightly over 4,000 square kilometres (1,500 sq mi).
  Fact 0.0: Cape Verde is also called Cabo Verde
  Fact 0.1: Cabo Verde is officially the Republic of Cabo Verde
  Fact 0.2: Cabo Verde is an island country
  Fact 0.3: Cabo Verde spans an archipelago of 10 volcanic islands
  Fact 0.4: The archipelago of Cabo Verde is in the central Atlantic Ocean
  Fact 0.5: Cabo Verde forms part of the Macaronesia ecoregion
  Fact 0.6: The Macaronesia ecoregion includes the Azores, Canary Islands, Madeira, and the Savage Isles
  Fact 0.7: In ancient times the islands of Cabo Verde were referred to as 'the Islands of the Blessed' or the 'Fortunate Isles'
  Fact 0.8: Cabo Verde is located 570 kilometres (350 mi) west of the Cape Verde Peninsula
  Fact 0.9: The Cape Verde Peninsula is off the coast of Northwest Africa
  Fact 0.10: The islands of Cabo Verde cover a combined area of slightly over 4,000 square kilometres (1,500 sq mi)
Sentence 1: ISO 3166-2:CV is the entry for Cabo Verde in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
  Fact 1.0: ISO 3166-2:CV is the entry for Cabo Verde in ISO 3166-2
  Fact 1.1: ISO 3166-2 is part of the ISO 3166 standard
  Fact 1.2: The ISO 3166 standard is published by the International Organization for Standardization (ISO)
  Fact 1.3: ISO 3166-2 defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1

Retrieved items:
<item 1>
Kexholm County
Kexholm County (, ) was a county of the Swedish Empire from 1634 to 1721, when the southern part was ceded to the Russian Empire in the Treaty of Nystad. The
capital of the county was Kexholm (), which today is Priozersk.
</item 1>

<item 2>
ISO 3166-2:JM
ISO 3166-2:JM is the entry for Jamaica in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 2>

<item 3>
Justice, West Virginia
Justice is a census-designated place in Mingo County, West Virginia, United States. Justice is located on U.S. Route 52 southeast of Gilbert. Justice has a post
office with ZIP code 24851. As of the 2010 census, its population was 412.
</item 3>

<item 4>
ISO 3166-2:KM
ISO 3166-2:KM is the entry for the Comoros in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 4>

<item 5>
Eswatini
A small, landlocked kingdom, Swaziland is bordered in the North, West and South by the Republic of South Africa and by Mozambique in the East. Swaziland has a
land area of 17,364 km2. Swaziland has four separate geographical regions. These run from North to South and are determined by altitude. Swaziland is located at
approximately 26°30'S, 31°30'E. Swaziland has a wide variety of landscapes, from the mountains along the Mozambican border to savannas in the east and rain
forest in the northwest. Several rivers flow through the country, such as the Great Usutu River.
</item 5>

<item 6>
Valley City State University
Valley City State University (VCSU) is an institution of higher learning in Valley City, North Dakota, United States, part of the eleven-member North Dakota
University System.
</item 6>

<item 7>
Burundi
Burundi (, ), officially the Republic of Burundi (, ; , or ), is a landlocked country amid the African Great Lakes region where East and Central Africa
converge. It is bordered by Rwanda to the north, Tanzania to the east and southeast, and the Democratic Republic of the Congo to the west; Lake Tanganyika lies
along its southwestern border. The capital is Gitega, having moved from Bujumbura in February 2019.
</item 7>

<item 8>
Bayville, New Jersey
Bayville is an unincorporated community located within Berkeley Township in Ocean County, New Jersey, United States. The area is served as United States Postal
Service ZIP Code 08721. As of the 2010 United States Census, the population for ZIP Code Tabulation Area (ZCTA) 08721 was 20,512. Central Regional High School
is the local high school for the area.
</item 8>

<item 9>
Namibia
Namibia (i/nəˈmɪbiə/, /næˈ-/), officially the Republic of Namibia (German:  Republik Namibia (help·info); Afrikaans: Republiek van Namibië) is a country in
southern Africa whose western border is the Atlantic Ocean. It shares land borders with Zambia and Angola to the north, Botswana to the east and South Africa to
the south and east. Although it does not border Zimbabwe, a part of less than 200 metres of the Zambezi River (essentially a small bulge in Botswana to achieve
a Botswana/Zambia micro-border) separates it from that country. Namibia gained independence from South Africa on 21 March 1990, following the Namibian War of
Independence. Its capital and largest city is Windhoek, and it is a member state of the United Nations (UN), the Southern African Development Community (SADC),
the African Union (AU), and the Commonwealth of Nations.
</item 9>

<item 10>
Poste Vaticane
Poste Vaticane is an organization responsible for postal service in Vatican City. The organization is part of the Post and Telegraphy Service.
</item 10>

<item 11>
Georgian Soviet Socialist Republic
Georgia, formally the Georgian Soviet Socialist Republic (Georgian SSR; ; ), was one of the republics of the Soviet Union from its inception in 1922 to its
breakup in 1991. Coterminous with the present-day republic of Georgia, it was based on the traditional territory of Georgia, which had existed as a series of
independent states in the Caucasus prior to annexation by the Russian Empire in 1801. Independent again as the Democratic Republic of Georgia in 1918, it was
annexed by Soviet forces, who invaded it in 1921. The Georgian SSR was subsequently formed, though from 1922 until 1936 it was a part of the Transcaucasian
Socialist Federative Soviet Republic, which existed as a union republic within the USSR. From November 18, 1989, the Georgian SSR declared its sovereignty over
Soviet laws. The republic was renamed the Republic of Georgia on November 14, 1990, and subsequently became independent before the dissolution of the Soviet
Union on April 9, 1991, whereupon each former SSR became a sovereign state.
</item 11>

<item 12>
Republic of the Congo
The Republic of the Congo (French: République du Congo), also known as the Congo - Brazzaville, the Congo Republic, West Congo, the former French Congo, or
simply the Congo, is a country in Central Africa. It is bordered by five countries: Gabon and the Atlantic Ocean to the west; Cameroon to the northwest; the
Central African Republic to the northeast; the Democratic Republic of the Congo to the east and south; and the Angolan exclave of Cabinda to the southwest.
</item 12>

<item 13>
Flag of Vatican City
The flag of Vatican City was adopted on June 7, 1929, the year Pope Pius XI signed the Lateran Treaty with Italy, creating a new independent state governed by
the Holy See. The Vatican flag is modeled on the 1808 yellow and white flag of the earlier Papal States, to which a papal tiara and keys were later added. The
Vatican (and the Holy See) also refer to it, interchangeably, as the flag of the Holy See.
</item 13>

<item 14>
Borcuchy
Borcuchy is a village in the administrative district of Gmina Bałtów, within Ostrowiec County, Świętokrzyskie Voivodeship, in south-central Poland. It lies
approximately north-west of Bałtów, north-east of Ostrowiec Świętokrzyski, and east of the regional capital Kielce.
</item 14>

<item 15>
Winchester, Illinois
Winchester is a city in and the county seat of Scott County, Illinois, United States. The population was 1,650 at the 2000 census. Winchester is part of the
Jacksonville Micropolitan Statistical Area.
</item 15>

<item 16>
ISO 3166-2:BN
ISO 3166-2:BN is the entry for Brunei in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 16>

<item 17>
WCNV
WCNV is a Public Radio formatted broadcast radio station licensed to Heathsville, Virginia, serving the Kilmarnock/Warsaw area. WCNV is owned and operated by
Commonwealth Public Broadcasting Corporation and is a repeater station of WCVE-FM.
</item 17>

<item 18>
Uccle-Stalle railway station
Uccle-Stalle railway station is a railway station in the municipality of Uccle in Brussels, Belgium. The station is operated by the National Railway Company of
Belgium and located on line 124 between the stations of Forest-East and Uccle-Calevoet. The station is named after the neighbourhood Stalle in Uccle.
</item 18>

<item 19>
Republic of the Congo
The Republic of the Congo ( , ), also known as Congo-Brazzaville, the Congo Republic, West Congo, ROC or simply the Congo, is a country located in the western
coast of Central Africa. It is bordered by five countries: Gabon to its west; Cameroon to its northwest and the Central African Republic to its northeast; the
Democratic Republic of the Congo to the southeast and the Angolan exclave of Cabinda to its south; and the Atlantic Ocean to its southwest.
</item 19>

<item 20>
Colonial Heights, Tennessee
Colonial Heights is a census-designated place (CDP) in Sullivan County, Tennessee, United States. The population was 6,934 at the 2010 census. It is part of the
Kingsport–Bristol (TN)–Bristol (VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area –
commonly known as the "Tri-Cities" region.
</item 20>

<item 21>
Vero Beach South, Florida
Vero Beach South is a census-designated place (CDP) in Indian River County, Florida, United States. The population was 23,092 at the 2010 census. It is part of
the Sebastian–Vero Beach Metropolitan Statistical Area.
</item 21>

<item 22>
Gallia Belgica
Provincia Belgica Province of the Roman Empire 22 BC -- 5th century Capital Durocortorum (modern Reims) Augusta Treverorum (modern Trier) Historical era
Antiquity Established after the Gallic Wars 22 BC Ended with Frankish Kingdoms 5th century Today part of Belgium France Luxembourg Germany < 90 Netherlands < 90
</item 22>

<item 23>
CJCW
CJCW is a Canadian radio station broadcasting at 590 AM in Sussex, New Brunswick. The station plays an adult contemporary format and is owned & operated by the
Maritime Broadcasting System. The station has been on the air since June 1975.
</item 23>

<item 24>
South Central Coast
South Central Coast (Vietnamese: Duyên hải Nam Trung Bộ) is one of the regions of Vietnam. It consists of the independent municipality of Đà Nẵng and seven
other provinces. The two southern provinces Ninh Thuận and Bình Thuận are sometimes seen as part of the Southeast region.The Paracel Islands (Hoàng Sa
District), and Spratly Islands (Trường Sa District), are also part of this region.
</item 24>

<item 25>
East Prussia
After the expulsion of the German population ethnic Russians, Belarusians, and Ukrainians were settled in the northern part. In the Soviet part of the region, a
policy of eliminating all remnants of German history was pursued. All German place names were replaced by new Russian names. The exclave was a military zone,
which was closed to foreigners; Soviet citizens could only enter with special permission. In 1967 the remnants of Königsberg Castle were demolished on the
orders of Leonid Brezhnev to make way for a new "House of the Soviets".
</item 25>

<item 26>
Republic of the Congo
Transport in the Republic of the Congo includes land, air and water transportation. The country's rail system was built by forced laborers during the 1930s and
largely remains in operation. There are also over 1000 km of paved roads and two major international airports (Maya-Maya Airport and Pointe Noire Airport) which
have flights to Paris and many African cities. The country also has a large port on the Atlantic Ocean at Pointe-Noire and others along the Congo River at
Brazzaville and Impfondo.
</item 26>

<item 27>
ISO 3166-2:DM
ISO 3166-2:DM is the entry for Dominica in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 27>

<item 28>
Guinea-Bissau
Only 14% of the population speaks Portuguese, established as the official language in the colonial period. Almost half the population (44%) speaks Crioulo, a
Portuguese-based creole language, and the remainder speak a variety of native African languages. The main religions are African traditional religions and Islam;
there is a Christian (mostly Roman Catholic) minority. The country's per-capita gross domestic product is one of the lowest in the world.
</item 28>

<item 29>
ISO 3166-2:BT
ISO 3166-2:BT is the entry for Bhutan in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 29>

<item 30>
ISO 3166-2:AI
ISO 3166-2:AI is the entry for Anguilla in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 30>

<item 31>
Bukovina
A region of Moldavia during the Middle Ages, the territory of what became known as Bukovina was, from 1774 to 1918, an administrative division of the Habsburg
Monarchy, the Austrian Empire, and Austria-Hungary. After World War I, Romania established its control over Bukovina. In 1940, the northern half of Bukovina was
annexed by the Soviet Union in violation of the Molotov–Ribbentrop Pact, and currently is part of Ukraine.
</item 31>

<item 32>
Norfolk Island
nf
</item 32>

<item 33>
Virginia, Lempira
Virginia is located in Lempira Honduras and shares a border with El Salvador. Many Virginians travel to El Salvador to do their shopping, because the Honduran
cities are far away from Virginia.
</item 33>

<item 34>
ISO 3166-2:GN
ISO 3166-2:GN is the entry for Guinea in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 34>

<item 35>
East Timor
567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States
Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national
languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
</item 35>

<item 36>
Lâm Đồng Province
Lâm Đồng () is a province located in the Central Highlands () region of Vietnam. Its capital is Da Lat. Lâm Đồng borders Khánh Hòa Province and Ninh Thuận
Province to the east, Đồng Nai Province to the southwest, Bình Thuận Province to the southeast, Đắk Lắk Province to the north, and Đắk Nông Province to the
northwest. It is the only Central Highlands province which does not share its western border with Cambodia.
</item 36>

<item 37>
ISO 3166-2:CH
ISO 3166-2:CH is the entry for Switzerland in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 37>

<item 38>
Western Region (Ghana)
The Western Region is located in south Ghana, spreads from the Ivory Coast border in the west to the Central region in the east, includes the capital and large
twin city of Sekondi - Takoradi on the coast, coastal Axim, and a hilly inland area including Elubo. It includes Ghana's southernmost location, Cape Three
Points, where crude oil was discovered in commercial quantities in June 2007. The Western Region enjoys a long coastline that stretches from South Ghana's
border with Ivory Coast to the Western region's boundary with the Central Region on the east.
</item 38>

<item 39>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 39>

<item 40>
Los Cabos International Airport
Los Cabos International Airport (IATA: SJD, ICAO: MMSD) is the sixth - busiest airport in Mexico, located at San José del Cabo in Los Cabos Municipality, Baja
California Sur state, Mexico.
</item 40>

<item 41>
Area codes 978 and 351
Area code 978 was created as a split from area code 508 on September 1, 1997 and covers north central and most of northeastern Massachusetts (LATA code 128).
Use of 978 became mandatory February 1, 1998. Prior to when this area was served by 508 (July 1988), it was served only by the 617 area code, along with the
rest of the eastern two - thirds of the state. 351 has been sharing the service area since May 2, 2001. Since then, 10 digit local dialing is mandatory.
</item 41>

<item 42>
North Island College
North Island College (NIC) is a community college located primarily on Vancouver Island, British Columbia, Canada. NIC facilities include four campuses and
three centres serving a population of 157,000 and a geographic region of 80,000 square kilometers.
</item 42>

<item 43>
Cormoret
Cormoret is a municipality in the Jura bernois administrative district in the canton of Bern in Switzerland. It is located in the French-speaking part of the
canton in the Jura mountains.
</item 43>

<item 44>
ISO 3166-2:BE
ISO 3166-2:BE is the entry for Belgium in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g. provinces or states) of all countries coded in ISO 3166-1.
</item 44>

<item 45>
Upper Mississippi River Valley AVA
The Upper Mississippi River Valley AVA is an American Viticultural Area covering 29,914 square miles (77,477 square kilometers, or 19,144,960 acres) located
along the Upper Mississippi River and its tributaries in northwest Illinois, northeast Iowa, southeast Minnesota and southwest Wisconsin. Certified by the
United States Department of the Treasury's Alcohol and Tobacco Tax and Trade Bureau on July 22, 2009, it is the largest AVA in the United States. The AVA
encompasses an area 50 times larger than the Bordeaux wine regions of France.
</item 45>

<item 46>
Somerset Victoria County History
The Somerset Victoria County History is an encyclopaedic history of the county of Somerset in England, forming part of the overall Victoria County History of
England founded in 1899 in honour of Queen Victoria. With ten volumes published in the series A History of the County of Somerset, the Somerset VCH is among the
most substantial of the Victoria County Histories.
</item 46>

<item 47>
List of countries and territories with the Union Jack displayed on their flag
This is a list of countries and territories with a flag that incorporates the Union Jack. Six Commonwealth nations have the Union Jack on their national flag.
The first Commonwealth country to drop the Union Jack was Canada in 1965, after adopting a new national flag. The most recent country to drop the Union Jack
from its flag was South Africa in 1994, after adopting a new national flag. The only overseas territory without the Union Jack on its current flag is Gibraltar.
</item 47>

<item 48>
ISO 3166-2:AL
ISO 3166-2:AL is the entry for Albania in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 48>

<item 49>
Česká Třebová
Česká Třebová (; ) is a town in the Pardubice Region of the Czech Republic. The city is located in the east of the Czech Republic. It is the fourth most
populated city and second largest in the Pardubice Region. Česká Třebová is spread over 41 km² and the population is about 15,500 citizens. The city of Česká
Třebová is divided into 6 cadastral areas: Česká Třebová, Kozlov, Lhotka, Parník, Skuhrov and Svinná.
</item 49>

<item 50>
ISO 3166-2:HU
ISO 3166-2:HU is the entry for Hungary in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 50>

<item 51>
Chile
The Central Bank of Chile in Santiago serves as the central bank for the country. The Chilean currency is the Chilean peso (CLP). Chile is one of South
America's most stable and prosperous nations, leading Latin American nations in human development, competitiveness, income per capita, globalization, economic
freedom, and low perception of corruption. Since July 2013, Chile is considered by the World Bank as a ``high - income economy ''.
</item 51>

<item 52>
ISO 3166-2:GA
ISO 3166-2:GA is the entry for Gabon in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 52>

<item 53>
CKSY-FM
CKSY-FM is a radio station located in Chatham-Kent, Ontario. Owned by Blackburn Radio, the station broadcasts an adult contemporary format on 94.3 FM. CKSY is
co-owned with adult-hits station CKUE-FM and country-formatted CFCO-AM-FM.
</item 53>

<item 54>
Stirling, New Jersey
Stirling is an unincorporated community located within Long Hill Township in Morris County, New Jersey, United States. The area is served as United States
Postal Service ZIP Code 07980.
</item 54>

<item 55>
Czech Republic
Czechoslovakia remained the only democracy in this part of Europe in the interwar period. However, the Czech part of Czechoslovakia was occupied by Germany in
World War II, while the Slovak region became the Slovak Republic; Czechoslovakia was liberated in 1945 by the armies of the Soviet Union and the United States.
The Czech country lost the majority of its German - speaking inhabitants after they were expelled following the war. The Communist Party of Czechoslovakia won
the 1946 elections and after the 1948 coup d'état, Czechoslovakia became a one - party communist state under Soviet influence. In 1968, increasing
dissatisfaction with the regime culminated in a reform movement known as the Prague Spring, which ended in a Soviet - led invasion. Czechoslovakia remained
occupied until the 1989 Velvet Revolution, when the communist regime collapsed and market economy was reintroduced. On 1 January 1993, Czechoslovakia peacefully
dissolved, with its constituent states becoming the independent states of the Czech Republic and Slovakia. The Czech Republic joined NATO in 1999 and the EU in
2004.
</item 55>

<item 56>
Vero Beach, Florida
63 km) Water 1.91 sq mi (4.93 km) 14.31% Elevation 13 ft (4 m) Population (2010) City 15,220 Estimate (2016) 16,751 Density 1,464.38 / sq mi (565.42 / km) Metro
130,100 Census Bureau Time zone Eastern (EST) (UTC - 5) Summer (DST) EDT (UTC - 4) ZIP codes 32960 thru 32969 Area code (s) 772 FIPS code 12 - 74150 GNIS
feature ID 0292760 Website http://www.covb.org
</item 56>

<item 57>
Xorazm Region
Xorazm Region (Uzbek: Xorazm viloyati, Хоразм вилояти, خارەزم ۋىلايەتى) or Khorezm Region as it is still more commonly known, is a viloyat (region) of
Uzbekistan located in the northwest of the country in the lower reaches of the Amu-Darya River. It borders with Turkmenistan, Karakalpakstan, and Bukhara
Region. It covers an area of 6,464 square kilometres (2,496 sq mi). The population is estimated to be around 1,776,700, with some 80% living in rural areas.
</item 57>

<item 58>
CBVE-FM
Although it is a semi-satellite of CBME-FM in Montreal, most of the station's operations are in Quebec City except for master control, which is based at the
Canadian Broadcasting Centre in Toronto.
</item 58>

<item 59>
ISO 3166-2:BY
ISO 3166-2:BY is the entry for Belarus in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 59>

<item 60>
ISO 3166-2:IN
ISO 3166-2:IN is the entry for India in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 60>

<item 61>
Vevče
Vevče (; in older sources also "Velče") is a formerly independent settlement in the eastern part of the capital Ljubljana in central Slovenia. It was part of
the traditional region of Upper Carniola and is now included with the rest of the municipality in the Central Slovenia Statistical Region.
</item 61>

<item 62>
CKVI-FM
CKVI-FM is a Canadian community radio station, owned and operated by Kingston Collegiate and Vocational Institute in Kingston, Ontario. The station broadcasts
at 91.9 on the FM dial, and uses the on-air brand "The Cave". CKVI was the first high school radio station to be granted a broadcasting license by the CRTC.
</item 62>

<item 63>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 63>

<item 64>
Cape Verde
Cape Verde ( (listen)) or Cabo Verde ( (listen), ) (Portuguese: Cabo Verde, pronounced [ˈkabu ˈveɾdɨ]), officially the Republic of Cabo Verde, is an island
country spanning an archipelago of 10 volcanic islands in the central Atlantic Ocean. It forms part of the Macaronesia ecoregion, along with the Azores, Canary
Islands, Madeira, and the Savage Isles. In ancient times these islands were referred to as "the Islands of the Blessed" or the "Fortunate Isles". Located 570
kilometres (350 mi) west of the Cape Verde Peninsula off the coast of Northwest Africa, the islands cover a combined area of slightly over 4,000 square
kilometres (1,500 sq mi).
</item 64>

<item 65>
BorsodChem
Wanhua-BorsodChem – as the European member of the Wanhua Group – is a leading chemical raw material manufacturing company headquartered in Kazincbarcika,
Hungary. The company specialized for isocyanates (MDI, TDI), PVC and chlor-alkali (vinyl) businesses. The main production site is located in Kazincbarcika,
Hungary but the production is also supported by other European production capacities located in Ostrava, the Czech Republic and Kędzierzyn-Koźle, Poland.
Several branch offices are available in Hungary, Belgium, the Czech Republic, Croatia, Italy and Poland.
</item 65>

<item 66>
Vevay, Indiana
Vevay ( ) is a town located in Jefferson Township, Switzerland County, Indiana, United States, along the Ohio River. It is the county seat of Switzerland
County. The population was 1,683 at the 2010 census.
</item 66>

<item 67>
Amílcar Cabral International Airport
Amílcar Cabral International Airport , also known as Sal International Airport, is the main international airport of Cabo Verde. The airport is named after the
revolutionary leader Amílcar Cabral. It is located two km west-southwest from Espargos on Sal Island. Sal was the main hub for the national airline, TACV; now
it serves as a base for carrier Cabo Verde Express. This airport was also one of NASA's locations for a facility to handle the Space Shuttle after reentering
from orbit.
</item 67>

<item 68>
KVCK (AM)
KVCK (1450 AM) is a radio station broadcasting a classic hits format to the Wolf Point, Montana, United States, area. The station is owned by WolfTrax
Broadcasting, LLC, and features programming from ABC Radio.
</item 68>

<item 69>
University of Kolwezi
The University of Kalemie (UNIKOL) is a public university in the Democratic Republic of the Congo, located in the province of Katanga, city of Kolwezi. At its
creation, it was an "Extension of the University of Lubumbashi", then called "University Centre of Kolwezi (C.U.K.)". Instruction is in French.
</item 69>

<item 70>
Fort Collinson
Fort Collinson was a Hudson's Bay Company trading post (Post Number B.405) located on Victoria Island in the Northwest Territories, Canada. It is situated on
the Prince Albert Peninsula on the north side of Walker Bay, just north of Minto Inlet.
</item 70>

<item 71>
WGCK-FM
WGCK-FM is a Contemporary Christian-formatted broadcast radio station licensed to Coeburn, Virginia, serving Dickenson and Wise counties in Virginia and Letcher
County in Kentucky. WGCK-FM is owned and operated by Letcher County Broadcasting, Inc.
</item 71>

<item 72>
Cayman Islands
The Cayman Islands (/ ˈkeɪmən / or / keɪˈmæn /) is an autonomous British Overseas Territory in the western Caribbean Sea. The 264 - square - kilometre (102 -
square - mile) territory comprises the three islands of Grand Cayman, Cayman Brac and Little Cayman located south of Cuba, northeast of Costa Rica, north of
Panama, east of Mexico and northwest of Jamaica. Its population is approximately 60,765, and its capital is George Town.
</item 72>

<item 73>
Society of Communist Czechoslovakia
Czechoslovakia, of all the East European countries, entered the postwar era with a relatively balanced social structure and an equitable distribution of
resources. Despite some poverty, overall it was a country of relatively well-off workers, small-scale producers, farmers, and a substantial middle class. Nearly
half the population was in the middle-income bracket. Ironically, perhaps, it was balanced and relatively prosperous Czechoslovakia that carried nationalization
and income redistribution further than any other East European country. By the mid-1960s, the complaint was that leveling had gone too far. Earning
differentials between blue-collar and white-collar workers were lower than in any other country in Eastern Europe. Further, equitable income distribution was
combined in the late 1970s with relative prosperity. Along with East Germany and Hungary, Czechoslovakia enjoyed one of the highest standards of living of any
of the Warsaw Pact countries through the 1980s.
</item 73>

<item 74>
Nickelsville, Virginia
Nickelsville is a town in Scott County, Virginia, United States. The population was 383 at the 2010 census. It is part of the Kingsport–Bristol (TN)–Bristol
(VA) Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the
"Tri-Cities" region.
</item 74>

<item 75>
.cs
.cs was for several years the country code top-level domain (ccTLD) for Czechoslovakia. However, the country split into the Czech Republic and Slovakia in 1993,
and the two new countries were soon assigned their own ccTLDs: .cz and .sk respectively. The use of .cs was gradually phased out, and the ccTLD was deleted some
time around January 1995.
</item 75>

<item 76>
Liechtenstein
Liechtenstein is bordered by Switzerland to the west and south and Austria to the east and north. It is Europe's fourth-smallest country, with an area of just
over 160 square kilometres (62 square miles)  and a population of 37,877. Divided into 11 municipalities, its capital is Vaduz, and its largest municipality is
Schaan. It is also the smallest country to border two countries.Economically, Liechtenstein has one of the highest gross domestic products per person in the
world when adjusted for purchasing power parity. It was once known as a billionaire tax haven, but is no longer on any blacklists of uncooperative tax haven
countries (see taxation section).
</item 76>

<item 77>
CFVS-DT
CFVS-DT (branded on-air as V Abitibi-Témiscamingue) is a French language television station affiliated with V, serving Quebec's Abitibi-Témiscamingue region
that is licensed to Val-d'Or, Quebec, Canada. It broadcasts a digital signal on UHF channel 15 (or virtual channel 25.1 via PSIP) from a transmitter near Route
Québec Lithium in La Corne, and operates a rebroadcaster in Rouyn-Noranda (CFVS-DT-1) on UHF channel 20. Both transmitters flash-cut to digital on September 1,
2011.
</item 77>

<item 78>
Guinea-Bissau
Beginning around 2005, drug traffickers based in Latin America began to use Guinea-Bissau, along with several neighboring West African nations, as a
transshipment point to Europe for cocaine. The nation was described by a United Nations official as being at risk for becoming a "narco-state". The government
and the military have done little to stop drug trafficking, which increased after the 2012 coup d'état.
</item 78>

<item 79>
Dominican Republic
The Dominican Republic (Spanish: República Dominicana (reˈpuβliˌka ðoˌminiˈkana)) is a country located in the island of Hispaniola, in the Greater Antilles
archipelago of the Caribbean region. It occupies the eastern five - eighths of the island, which it shares with the nation of Haiti, making Hispaniola one of
two Caribbean islands, along with Saint Martin, that are shared by two countries. The Dominican Republic is the second - largest Caribbean nation by area (after
Cuba) at 48,445 square kilometers (18,705 sq mi), and third by population with approximately 10 million people, of which approximately three million live in the
metropolitan area of Santo Domingo, the capital city.
</item 79>

<item 80>
ISO 3166-2:BR
ISO 3166-2:BR is the entry for Brazil in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g. provinces or states) of all countries coded in ISO 3166-1.
</item 80>

<item 81>
Cargo Records (UK)
Cargo Records is a record label based in London, England, which distributes musical recordings in the United Kingdom and Europe. The company currently
distributes records in a wide variety of genres, both as a label in its own right and as a distributor for other independent record labels.
</item 81>

<item 82>
ISO 3166-2:AD
ISO 3166-2:AD is the entry for Andorra in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 82>

<item 83>
Kokkuthoduvai
Kokkuthoduvai or Kokkuththoduvai (pronounced Kokkuth-thodu-vai) is a Town in the Mullaitivu District, Sri Lanka. Some say it translates to
'a-place-where-you-can-touch-the-Egret'. It is located about 30 km South-east of the District capital Mullaitivu. It is a coastal town, located next to Kokkilai
lagoon.
</item 83>

<item 84>
Comox Valley
The Comox Valley is a region on the east coast of Vancouver Island, British Columbia, Canada, that includes the city of Courtenay, the town of Comox, the
village of Cumberland, and the unincorporated settlements of Royston, Union Bay, Fanny Bay, Black Creek and Merville. The communities of Denman Island and
Hornby Island are also considered part of the Comox Valley. The Comox Valley contains the 61st largest metropolitan area in Canada with a population of about
54,000.
</item 84>

<item 85>
Belview, Virginia
Belview is a census-designated place in Montgomery County, Virginia, just southeast of Radford Army Ammunition Plant. The population as of the 2010 Census was
891.
</item 85>

<item 86>
Chongzuo
Chóngzuǒ (; ) is a prefecture-level city in the south of Guangxi Zhuang Autonomous Region along the Sino-Vietnamese border. It is home to one of China's largest
Zhuang populations.
</item 86>

<item 87>
Republic of the Congo
The capital, Brazzaville, is located on the Congo River, in the south of the country, immediately across from Kinshasa, the capital of the Democratic Republic
of the Congo.
</item 87>

<item 88>
Communications in Somalia
On 1 November 2013, international postal services for Somalia officially resumed. The Universal Postal Union is now assisting the Somali Postal Service to
develop its capacity, including providing technical assistance and basic mail processing equipment.
</item 88>

<item 89>
El Salvador
El Salvador lies in the isthmus of Central America between latitudes 13 ° and 15 ° N, and longitudes 87 ° and 91 ° W. It stretches 270 km (168 mi) from west -
northwest to east - southeast and 142 km (88 mi) north to south, with a total area of 21,041 km (8,124 sq mi). As the smallest country in continental America,
El Salvador is affectionately called Pulgarcito de America (the ``Tom Thumb of the Americas ''). The highest point in El Salvador is Cerro El Pital, at 2,730
metres (8,957 ft), on the border with Honduras.
</item 89>

<item 90>
ISO 3166-2:JP
ISO 3166-2:JP is the entry for Japan in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g.provinces or states) of all countries coded in ISO 3166-1.
</item 90>

<item 91>
Cork (city)
Cork City is at the heart of industry in the south of Ireland. Its main area of industry is pharmaceuticals, with Pfizer Inc. and Swiss company Novartis being
big employers in the region. The most famous product of the Cork pharmaceutical industry is Viagra. Cork is also the European headquarters of Apple Inc. where
over 3,000 staff are involved in manufacturing, R&D and customer support. Logitech and EMC Corporation are also important IT employers in the area. Three
hospitals are also among the top ten employers in the city (see table below).
</item 91>

<item 92>
Vatican Cricket Team
The Vatican Cricket Team is an amateur cricket team established by the Vatican to help establish ties between the Catholic Church and countries and regions
where the sport is popular including India and the Caribbean and to encourage inter-faith dialogue.
</item 92>

<item 93>
Djibouti
Djibouti ( (listen) jih-BOO-tee; Afar: Yibuuti, Arabic: جيبوتي‎ Jībūtī, French: Djibouti, Somali: Jabuuti, officially the Republic of Djibouti) is a country
located in the Horn of Africa. It is bordered by Eritrea in the north, Ethiopia in the west and south, and Somalia in the southeast. The remainder of the border
is formed by the Red Sea and the Gulf of Aden at the east. Djibouti occupies a total area of 23,200 km2 (8,958 sq mi). The state of Djibouti is predominantly
inhabited by two ethnic groups, the Somali and the Afar people, the Somalis being the major ethnic group of the country.
</item 93>

<item 94>
ISO 3166-2:GR
ISO 3166-2:GR is the entry for Greece in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 94>

<item 95>
Czech language
Around the sixth century AD, a tribe of Slavs arrived in a portion of Central Europe. According to legend they were led by a hero named Čech, from whom the word
"Czech" derives. The ninth century brought the state of Great Moravia, whose first ruler (Rastislav of Moravia) invited Byzantine ruler Michael III to send
missionaries in an attempt to reduce the influence of East Francia on religious and political life in his country. These missionaries, Constantine and
Methodius, helped to convert the Czechs from traditional Slavic paganism to Christianity and established a church system. They also brought the Glagolitic
alphabet to the West Slavs, whose language was previously unwritten. This language, later known as Proto-Czech, was beginning to separate from its fellow West
Slavic hatchlings Proto-Slovak, Proto-Polish and Proto-Sorbian. Among other features, Proto-Czech was marked by its ephemeral use of the voiced velar fricative
consonant (/ɣ/) and consistent stress on the first syllable.
</item 95>

<item 96>
Czech language
Czech, the official language of the Czech Republic (a member of the European Union since 2004), is one of the EU's official languages and the 2012 Eurobarometer
survey found that Czech was the foreign language most often used in Slovakia. Economist Jonathan van Parys collected data on language knowledge in Europe for
the 2012 European Day of Languages. The five countries with the greatest use of Czech were the Czech Republic (98.77 percent), Slovakia (24.86 percent),
Portugal (1.93 percent), Poland (0.98 percent) and Germany (0.47 percent).
</item 96>

<item 97>
Area code 607
North American area code 607 is a state of New York telephone area code servicing parts of its Southern Tier (which borders Pennsylvania). It was split from
parts of area codes 315 and 716 in 1954. Initially, in the late 1940s, area codes with a middle digit of ``0 ''(x0x - xxx - xxxx) were assigned only to
jurisdictions covering an entire state. Along with 507 in Minnesota and 606 in Kentucky, 607 was among the first such area codes to be added to a jurisdiction.
</item 97>

<item 98>
ISO 3166-2:CV
ISO 3166-2:CV is the entry for Cabo Verde in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO),
which defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 98>

<item 99>
Kaliningrad
Kaliningrad (Russian: Калининград, IPA: (kəljɪnjɪnˈɡrat); former German name: Königsberg; Yiddish: קעניגסבערג, Kenigsberg; Russian: Кёнигсберг, tr. Kyonigsberg;
Old Prussian: Twangste, Kunnegsgarbs, Knigsberg) is the administrative center of Kaliningrad Oblast, a Russian exclave between Poland and Lithuania on the
Baltic Sea.
</item 99>

<item 100>
Czech language
The languages have not undergone the deliberate highlighting of minor linguistic differences in the name of nationalism as has occurred in the Bosnian, Serbian
and Croatian standards of Serbo-Croatian. However, most Slavic languages (including Czech) have been distanced in this way from Russian influences because of
widespread public resentment against the former Soviet Union (which occupied Czechoslovakia in 1968). Czech and Slovak form a dialect continuum, with great
similarity between neighboring Czech and Slovak dialects. (See "Dialects" below.)
</item 100>
=== END ITEM id=40e838d1fe95e15e ===
