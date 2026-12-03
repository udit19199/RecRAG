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

=== ITEM id=f8238a551a4e7fad ===
Gold sentences and facts:
Sentence 0: The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University of Arizona (as is sister station KUAS 27).
  Fact 0.0: The Tucson metro area is served by many local television stations.
  Fact 0.1: The Tucson metro area is the 68th largest designated market area (DMA) in the U.S.
  Fact 0.2: The Tucson DMA has 433,310 homes.
  Fact 0.3: The Tucson DMA's 433,310 homes are 0.39% of the total U.S.
  Fact 0.4: The Tucson DMA is limited to the three counties of southeastern Arizona: Pima, Santa Cruz, and Cochise.
  Fact 0.5: The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW).
  Fact 0.6: KUAT-TV 6 is a PBS affiliate run by the University of Arizona.
  Fact 0.7: KUAS 27 is a sister station of KUAT-TV 6.
Sentence 1: Eric Marcus Municipal Airport is a county-owned, public-use airport in Pima County, Arizona, United States. It is located north of the central business district of Ajo and is about southwest of Phoenix. The airport was renamed on February 11, 2006; it was formerly known as Ajo Municipal Airport.
  Fact 1.0: Eric Marcus Municipal Airport is a county-owned, public-use airport in Pima County, Arizona, United States.
  Fact 1.1: Eric Marcus Municipal Airport is located north of the central business district of Ajo.
  Fact 1.2: Eric Marcus Municipal Airport is located about southwest of Phoenix.
  Fact 1.3: The airport was renamed on February 11, 2006.
  Fact 1.4: The airport was formerly known as Ajo Municipal Airport.
Sentence 2: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 2.0: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona.
  Fact 2.1: The agency manages the natural resources, parks, and recreation offerings within Pima County.
  Fact 2.2: The agency's offerings within Pima County include Tucson, AZ.

Retrieved items:
<item 1>
Charleston, South Carolina
During this period, the Weapons Station was the Atlantic Fleet's loadout base for all nuclear ballistic missile submarines. Two SSBN "Boomer" squadrons and a
submarine tender were homeported at the Weapons Station, while one SSN attack squadron, Submarine Squadron 4, and a submarine tender were homeported at the
Naval Base. At the 1996 closure of the station's Polaris Missile Facility Atlantic (POMFLANT), over 2,500 nuclear warheads and their UGM-27 Polaris, UGM-73
Poseidon, and UGM-96 Trident I delivery missiles (SLBM) were stored and maintained, guarded by a U.S. Marine Corps security force company.
</item 1>

<item 2>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 2>

<item 3>
Sanpolino (Brescia Metro)
Sanpolino is a station of the Brescia Metro, in the city of Brescia in northern Italy. The station is located in the centre of Sanpolino, a densely populated
modern and innovative suburb of Brescia.
</item 3>

<item 4>
São José dos Campos
São José dos Campos (, meaning Saint Joseph of the Fields) is a major city and the seat of the municipality of the same name in the state of São Paulo, Brazil.
One of the leading industrial and research centers with emphasis in aerospace sciences in Latin America, the city is located in the Paraíba Valley, between the
two most active production and consumption regions in the country, São Paulo ( from the city) and Rio de Janeiro (). It is the main city of the Metropolitan
Region of Vale do Paraíba e Litoral Norte. A native of São José dos Campos is called a "joseense" ().
</item 4>

<item 5>
Cedar Bayou
Cedar Bayou is a salt water channel on the Texas coast that separates San Jose Island from Matagorda Island. The pass serves as a water exchange between the
Gulf of Mexico and the San Antonio, Matagorda and Aransas Bay systems.
</item 5>

<item 6>
Marshall Islands International Airport
Marshall Islands International Airport , also known as Amata Kabua International Airport, is located in the western part of Rairok on the south side of Majuro
Atoll, the capital of the Republic of the Marshall Islands. The airport was built during World War II (1943) on Anenelibw and Lokojbar islets. It replaced
Majuro Airfield, a coral-surfaced airstrip at Delap Island near the eastern end of Majuro Atoll that had been originally constructed by Japanese occupation
forces in 1942.
</item 6>

<item 7>
Marathon County Historical Museum
The Marathon County Historical Museum is museum located in Wausau, Marathon County, Wisconsin, United States. It is located in the Cyrus Carpenter Yawkey House,
a house listed on the National Register of Historic Places in 1974. The house is a significant example of Classical Revival architecture.
</item 7>

<item 8>
KAPE
KAPE (1550 AM, "Cape Radio 1550") is an American radio station licensed to serve the community of Cape Girardeau, Missouri. The station is owned by Withers
Broadcasting and the broadcast license is held by Withers Broadcasting Company of Missouri, LLC.
</item 8>

<item 9>
José Antunes Sobrinho
In the original city plan, the interstate buses should also stop at the Central Station. Because of the growth of Brasília (and corresponding growth in the bus
fleet), today the interstate buses leave from the older interstate station (called Rodoferroviária), located at the western end of the Eixo Monumental. The
Central Bus Station also contains a main metro station. A new bus station was opened in July 2010. It is on Saída Sul (South Exit) near Parkshopping Mall and
with its metro station, and it's also an inter-state bus station, used only to leave the Federal District.
</item 9>

<item 10>
Western Air Defense Sector
The WADS is one of two Sectors responsible to the North American Aerospace Defense Command (NORAD) and the Continental NORAD Region for peacetime air
sovereignty, strategic air defense, and airborne counter-drug operations in the continental United States. The other sector is the Eastern Air Defense Sector
(EADS). There was a third Sector, the Southeast Air Defense Sector, located at Tyndall Air Force Base in Florida; but it was closed in 2006.
</item 10>

<item 11>
Zona Universitària station
Zona Universitària is a station in the Barcelona Metro and Trambaix networks, in the Les Corts district of Barcelona. It is currently the western terminus of
metro line L3 and L9. Also it's served by tram lines T1, T2 and T3. It is named after the Universitat de Barcelona campus of the same name.
</item 11>

<item 12>
Miles railway station
Miles railway station is located on the Western line in Queensland, Australia. It serves the town of Miles. The station has one platform, opening in 1878.
</item 12>

<item 13>
Philadelphia
Two airports serve Philadelphia: the Philadelphia International Airport (PHL), straddling the southern boundary of the city, and the Northeast Philadelphia
Airport (PNE), a general aviation reliever airport in Northeast Philadelphia. Philadelphia International Airport provides scheduled domestic and international
air service, while Northeast Philadelphia Airport serves general and corporate aviation. In 2013, Philadelphia International Airport was the 15th busiest
airport in the world measured by traffic movements (i.e. takeoffs and landings). It is also the second largest hub and primary international hub for American
Airlines.
</item 13>

<item 14>
Graz Airport
In early 21st century, the number of passengers exceeded the 750,000-mark and in 2004 was just below 900,000. This led to the final extension of the current
terminal building in 2003 and the construction of a second terminal in 2005.
</item 14>

<item 15>
Paamiut Airport
Paamiut Airport () is an airport located northeast of Paamiut, a town in the Sermersooq municipality in southwestern Greenland. It was built in 2007, replacing
the old heliport. It is the only airport between Nuuk and Narsarsuaq capable of serving STOL aircraft of Air Greenland.
</item 15>

<item 16>
Lake Ray Hubbard Transit Center
Lake Ray Hubbard Transit Center is a small bus-only station located on Duck Creek Dr. west of Broadway (Belt Line Rd.) in Garland, Texas (U.S.A.). It is owned
and operated by Dallas Area Rapid Transit, whose buses mostly serve Lake Ray Hubbard as well as South Garland Transit Center and Downtown Garland Station
</item 16>

<item 17>
Central do Brasil
Central do Brasil () is a major train station in the Brazilian city of Rio de Janeiro. It is the last stop of Rio's railway network, as well as a hub for
connection with the city subway and a bus station. Central do Brasil was also a preeminent stop in the interstate Central do Brasil railroad, which did link Rio
de Janeiro with São Paulo and Minas Gerais, though the railroad is now deactivated. The station is located in downtown Rio de Janeiro, along the Avenida
Presidente Vargas and across from the Campo de Santana park.
</item 17>

<item 18>
KPSD-FM
KPSD-FM (97.1 FM) is a radio station licensed to Eagle Butte, South Dakota. The station is owned by the South Dakota Bureau of Information and
Telecommunication, and is an affiliate of South Dakota Public Broadcasting's radio network.
</item 18>

<item 19>
Burnt Store Marina, Florida
Burnt Store Marina is a census-designated place (CDP) in Lee County, Florida, United States. The population was 1,271 at the 2000 census. It is part of the Cape
Coral-Fort Myers, Florida Metropolitan Statistical Area.
</item 19>

<item 20>
Traffic Department 2192
Traffic Department 2192 is a top down shooter game for IBM PC, developed by P-Squared Productions and released in 1994 by Safari Software and distributed by
Epic MegaGames. The full game contains three episodes (Alpha, Beta, Gamma), each with twenty missions, in which the player pilots a "hoverskid" about a war-torn
city to complete certain mission objectives. The game was released as freeware under the Creative Commons License CC BY-ND 3.0 in 2007.
</item 20>

<item 21>
Harris Switch Tower
Harris Switch Tower, also known as HG Tower or Harris Tower, is an interlocking tower in Harrisburg, Pennsylvania in the United States. The tower was built in
1929 by the Pennsylvania Railroad and remained in operation until it was closed in 1991 by Amtrak. Harris was purchased by the local chapter of the National
Railway Historical Society in 1992 and listed on the National Register of Historic Places in 1994.
</item 21>

<item 22>
Mount Meigs Campus
The Mount Meigs Campus is a juvenile corrections facility of the Alabama Department of Youth Services located in Mount Meigs, unincorporated Montgomery County;
the campus serves as the agency's administrative headquarters. The campus, which can house 264 boys, is next to Interstate 85 North and about east of Downtown
Montgomery. Since 2015, the separate J. Walter Wood Treatment facility for 24 girls is also located in the Mount Meigs Campus.
</item 22>

<item 23>
São José dos Quatro Marcos
São José dos Quatro Marcos is a municipality in the state of Mato Grosso in the Central-West Region of Brazil.
</item 23>

<item 24>
Central Wisconsin Airport
Central Wisconsin Airport , referred to as "C-Way", is a public airport located southeast of the central business district of Mosinee, in Marathon County,
Wisconsin, United States. It is owned by Marathon County and Portage County. It is included in the Federal Aviation Administration (FAA) National Plan of
Integrated Airport Systems for 2019–2023, in which it is categorized as a non-hub primary commercial service facility. It is the fifth busiest of eight
commercial airports in Wisconsin in terms of passengers served.
</item 24>

<item 25>
Portimão Airport
Portimão Airport is a small airport in "Montes de Alvor", near the city of Portimão in Algarve, Portugal. The airport has one single short asphalt runway in the
11/29 direction and is mainly used by general aviation, with parachuting being common from the airfield.
</item 25>

<item 26>
Boston
Logan Airport, located in East Boston and operated by the Massachusetts Port Authority (Massport), is Boston's principal airport. Nearby general aviation
airports are Beverly Municipal Airport to the north, Hanscom Field to the west, and Norwood Memorial Airport to the south. Massport also operates several major
facilities within the Port of Boston, including a cruise ship terminal and facilities to handle bulk and container cargo in South Boston, and other facilities
in Charlestown and East Boston.
</item 26>

<item 27>
Alpnach Air Base
The Air Base Alpnach (ICAO code LSMA) is a Swiss Air Force airfield near the town Alpnach in Canton of Obwalden in Switzerland. It has a concrete runway with a
length of and a width of , as well as several taxiways and hangars.
</item 27>

<item 28>
Tirusulam railway station
Tirusulam railway station is one of the railway stations of the Chennai Beach -- Chengalpattu section of the Chennai Suburban Railway Network. It serves the
neighbourhood of Tirusulam, a suburb of Chennai where the city's airport is located. It is located at a distance of 21 km from Chennai Beach terminus and is
situated on the GST Road across the airport, with an elevation of 20 m above sea level.
</item 28>

<item 29>
Freeflight International Airport
Freeflight International Airport, also known as Dyess Army Airfield, is a military airbase at Roi-Namur on Kwajalein Atoll, Marshall Islands. It is owned by the
United States Army. This airport is assigned the location identifier ROI by the FAA, but has received no designation by the IATA.
</item 29>

<item 30>
Halifax International Airport Authority
The Halifax International Airport Authority (HIAA) is a Canadian airport authority charged with operating Halifax Stanfield International Airport on behalf of
Transport Canada.
</item 30>

<item 31>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 31>

<item 32>
Eric Marcus Municipal Airport
Eric Marcus Municipal Airport is a county-owned, public-use airport in Pima County, Arizona, United States. It is located north of the central business district
of Ajo and is about southwest of Phoenix. The airport was renamed on February 11, 2006; it was formerly known as Ajo Municipal Airport.
</item 32>

<item 33>
CIBX-FM
CIBX-FM is a radio station in Fredericton, New Brunswick, Canada, broadcasting at 106.9 FM. The station is owned by Bell Media and plays a Top 40 radio format
branded on-air as "Capital FM". (Fredericton is the capital city of the Province of New Brunswick.)
</item 33>

<item 34>
Charlotte Douglas International Airport
Charlotte Douglas International Airport (IATA: CLT, ICAO: KCLT, FAA LID: CLT) is a joint civil - military public international airport located in Charlotte,
North Carolina, United States. Established in 1935 as Charlotte Municipal Airport, in 1954 the airport was renamed Douglas Municipal Airport after former
Charlotte mayor Ben Elbert Douglas Sr., who had overseen the airport's construction. The airport gained its current name in 1982 and, as of September 2017, it
is the second largest hub for American Airlines after Dallas / Fort Worth International Airport, with service to 161 domestic and international destinations. As
of 2016 it was the 11th busiest airport in the United States, ranked by passenger traffic and 6th by aircraft movements. It was also the 7th busiest airport in
the world ranked by aircraft movements However, Charlotte is the largest airport in the United States without any nonstop service to Asia, and it only ranks
19th by international passenger traffic. The airport serves as a major gateway to the Caribbean Islands. CLT covers 5,558 acres (2,249 ha) of land.
</item 34>

<item 35>
E Township, Maine
E is an unincorporated township located in Aroostook County, Maine, United States. It is part of the Central Aroostook Unorganized Territory and borders the
towns of Blaine to the east and Westfield to the north. As of the 1990 census, when it was still organized as a plantation, E Plantation had 64 residents.
However, in 1990 its residents decided to disorganize the community and give up control to the state in an effort to reduce taxes. K–12 education for the
community is provided by Maine School Administrative District 42, which also serves neighboring Blaine and Mars Hill. However, because E Plantation withdrew
from the school district following its disorganization, its students are tuitioned.
</item 35>

<item 36>
Nestor Morales Stadium
Nestor Morales Stadium is a baseball stadium in Humacao, Puerto Rico. The stadium, located at the Osvaldo Gil Bosch sports complex, is also used for soccer by
the Grises de Humacao double A baseball team and the Tornados de Humacao who play in the Puerto Rico Soccer League.
</item 36>

<item 37>
KABG
KABG (98.5 MHz) is an American radio station licensed to Los Alamos, New Mexico serving the Santa Fe and Albuquerque radio markets. It is owned by American
General Media and has a classic hits format playing top 40 hits mostly from the 1970s to the early 1990s. Its studios are located in Northeast Albuquerque and
the transmitter tower is located west of Los Alamos, New Mexico.
</item 37>

<item 38>
Southampton
Southampton Airport is a regional airport located in the town of Eastleigh, just north of the city. It offers flights to UK and near European destinations, and
is connected to the city by a frequent rail service from Southampton Airport (Parkway) railway station, and by bus services.
</item 38>

<item 39>
Arena Football League
For the 2013 season, the league's new national broadcast partner was the CBS Sports Network. CBSSN would air 19 regular season games and two playoff games. CBS
would also air the ArenaBowl, marking the first time since 2008 that the league's finale aired on network television. Regular season CBSSN broadcast games are
usually on Saturday nights. As the games are being shown live, the start times are not uniform as with most football broadcast packages, but vary with the time
zone in which the home team is located. This means that the AFL may appear either prior to or following the CBSSN's featured Major League Lacrosse game.
</item 39>

<item 40>
SP-83
The SP-83 is a highway in the southeastern part of the state of São Paulo in Brazil. The highway is known as the Rodovia Anel Viário José Roberto Magalhães
Teixeira in its entire length.
</item 40>

<item 41>
Tucson, Arizona
The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of
the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are:
KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University
of Arizona (as is sister station KUAS 27).
</item 41>

<item 42>
KMJQ
KMJQ, (Majic 102.1), is an Urban Adult Contemporary-formatted radio station located in Houston, Texas. Owned by Radio One, it is one of the most well-programmed
heritage urban contemporary stations in the U.S. and has a strong listenership repertoire among listeners in Houston. Co-owned with KBXX and KROI, its studios
are located in the Greenway Plaza district, and its 100 kW transmitter is based outside Missouri City, Texas. It is one of the high-ranking stations in Greater
Houston, commanding a Top 5 position according to Arbitron, with KMJQ sometimes reaching number-one on many reports.
</item 42>

<item 43>
Metropolitan Avenue/Lorimer Street station
Metropolitan Avenue/Lorimer Street is an underground New York City Subway station complex shared by the BMT Canarsie Line and the IND Crosstown Line. Located in
the Williamsburg neighborhood of Brooklyn, the complex is served by the G and L trains at all times.
</item 43>

<item 44>
Plymouth
Plymouth is the regional television centre of BBC South West. A team of journalists are headquartered at Plymouth for the ITV West Country regional station,
after a merger with ITV West forced ITV Westcountry to close on 16 February 2009. The main local newspapers serving Plymouth are The Herald and Western Morning
News with Radio Plymouth , BBC Radio Devon, Heart South West , and Pirate FM being the main local radio stations.
</item 44>

<item 45>
KTRP (AM)
KTRP (1450 AM) is a radio station licensed to serve the community of Notus, Idaho, United States. The station is owned by Centro Familiar Cristiano. KTRP is
silent .
</item 45>

<item 46>
PK Park
PK Park is named after former Oregon athletic director Pat Kilkenny, whose donations helped to fund the stadium. Designed by sport architect DLR Group, PK Park
has 3,000 fixed seats in the main seating bowl and a total capacity of 4,000 spectators. Fan amenities include a video board, landscaped areas for hospitality,
a tiered party plaza called "Fowl Territory", a picnic plaza, and eight upper level suites. It is located just east of Autzen Stadium; the baseball park was
built on the northeast section of the football stadium's parking lot.
</item 46>

<item 47>
Pegasus Plaza
Pegasus Plaza is a public park located in downtown Dallas, Texas. Located at the corner of Akard and Main Street in the Main Street District, the plaza takes
its name from Pegasus, the iconic sign atop the adjacent Magnolia Hotel and the mythical flying horse. The shaded plaza includes several fountains and is used
for concerts, festivals and Christmas celebrations.
</item 47>

<item 48>
T. F. Green Airport
T.F. Green International Airport (officially Theodore Francis Green Memorial State Airport) (IATA: PVD, ICAO: KPVD, FAA LID: PVD) is a public international
airport in Warwick, six miles (10 km) south of Providence, in Kent County, Rhode Island, United States. Opened in 1931, the airport was named for former Rhode
Island governor and longtime senator Theodore F. Green. Rebuilt in 1996, the renovated main terminal was named for former Rhode Island governor Bruce Sundlun.
It was the first state - owned airport in the United States.
</item 48>

<item 49>
KPBD
KPBD (89.3 FM) is a defunct American non-commercial educational radio station that was licensed to serve the community of Big Spring, the county seat of Howard
County, Texas. The station's broadcast license was held by Paulino Bernal Evangelism. The station began broadcasting in June 2005 and went dark in May 2009
which led to the cancellation of the station's broadcast license in June 2011.
</item 49>

<item 50>
CBVE-FM
Although it is a semi-satellite of CBME-FM in Montreal, most of the station's operations are in Quebec City except for master control, which is based at the
Canadian Broadcasting Centre in Toronto.
</item 50>

<item 51>
Plymouth Municipal Airport (New Hampshire)
Plymouth Municipal Airport is a public airport located in Plymouth, New Hampshire, three miles (5 km) north-west of the central business district of Plymouth,
in Grafton County, New Hampshire, USA. The airport is equipped with an AWOS III-PT which provides meteorological information to pilots and other interested
parties. It is included in the Federal Aviation Administration (FAA) National Plan of Integrated Airport Systems for 2017–2021, in which it is categorized as a
local general aviation facility.
</item 51>

<item 52>
Kifisias railway station
Kifisias railway station () is a railway station located on Kifisias Avenue in Marousi, Athens, Greece. The station is served by Proastiakos trains. It is on
the Athens Airport–Kiato railway line and was first opened on 30 July 2004. It is located in the middle of Motorway 6, at the interchange of Kifisias Avenue.
the station is served by three trains per hour to the airport, two to Ano Liosia and one to Kiato.
</item 52>

<item 53>
Tinson Pen Aerodrome
Tinson Pen Aerodrome in Kingston, Jamaica is the largest of Jamaica's three domestic airports. It is located on Marcus Garvey Drive, a major highway that links
Kingston to the nearby residential community of Portmore. The airport is also located near the Kingston Free Zone, a transshipment port. The airport caters
mainly to business travellers. The airport also provides a vital commercial link between the cities of Kingston and Montego Bay.
</item 53>

<item 54>
LaBelle Municipal Airport
LaBelle Municipal Airport is a public-use airport located south of the central business district of the city of LaBelle in Hendry County, Florida, United
States. The airport is publicly owned.
</item 54>

<item 55>
Locate Triulzi railway station
Locate Triulzi railway station is a railway station in Italy. Located on the Milan–Genoa railway, it serves the municipality of Locate di Triulzi.
</item 55>

<item 56>
KRSU (FM)
KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota. The station is owned by Minnesota Public Radio (MPR), and airs MPR's "Classical Music
Network", originating from KSJN in Minneapolis/St. Paul.
</item 56>

<item 57>
Amílcar Cabral International Airport
Amílcar Cabral International Airport , also known as Sal International Airport, is the main international airport of Cabo Verde. The airport is named after the
revolutionary leader Amílcar Cabral. It is located two km west-southwest from Espargos on Sal Island. Sal was the main hub for the national airline, TACV; now
it serves as a base for carrier Cabo Verde Express. This airport was also one of NASA's locations for a facility to handle the Space Shuttle after reentering
from orbit.
</item 57>

<item 58>
Zec de la Bessonne
The Zec de la Bessonne is a "zone d'exploitation contrôlée" (controlled harvesting area) (ZEC) near La Tuque in administrative region of Mauricie, in Quebec, in
Canada. A territory of was assigned in 1978 to the Zec.
</item 58>

<item 59>
KYSE
KYSE is a Regional Mexican radio station at 94.7 FM in El Paso, Texas, airing the "La Tricolor " format from its owner, Entravision Communications. The station
has been an Alternative Rock station KHRO (Hero 94.7) and Country stations KATM and KSET. Its studio facilities are located on North Mesa Street/Highway 20 in
northwest El Paso, and its transmitter is located atop the Franklin Mountains in the El Paso city limits.
</item 59>

<item 60>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 60>

<item 61>
Storck Barracks
Storck Barracks/Illesheim Kaserne is a United States Army facility adjacent to Illesheim, Germany, located about 15 miles northwest of Ansbach (Bavaria), about
240 miles south-southwest of Berlin.
</item 61>

<item 62>
McCormack, Minnesota
McCormack is an unorganized territory in Saint Louis County, Minnesota, United States; located near Hibbing and Balkan Township. The population was 237 at the
2000 census.
</item 62>

<item 63>
Troll Airfield
Troll Airfield is an airstrip located from the research station Troll in Princess Martha Coast in Queen Maud Land, Antarctica. Owned and operated by the
Norwegian Polar Institute, it consists of a runway on glacial blue ice on the Antarctic ice sheet. The airport is located at above mean sea level and is from
the coast.
</item 63>

<item 64>
Drassanes (Barcelona Metro)
Drassanes is a Barcelona Metro station located underneath "Portal de la Santa Madrona", just off "La Rambla" in the Ciutat Vella district of Barcelona. It is
named after the nearby "Drassanes Reials de Barcelona", the old shipyards that are now the home of the "Museu Marítim de Barcelona". It is the closest station
to the Port of Barcelona and one of the network's closest stations to the sea, and is served by TMB-operated Barcelona Metro line L3.
</item 64>

<item 65>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 65>

<item 66>
Saint Barthélemy
Saint Barthélemy was for many years a French commune forming part of Guadeloupe, which is an overseas region and department of France. Through a referendum in
2003, island residents sought separation from the administrative jurisdiction of Guadeloupe, and it was finally accomplished in 2007. The island of Saint
Barthélemy became an Overseas Collectivity (COM). A governing territorial council was elected for its administration, which has provided the island with a
certain degree of autonomy. The Hotel de Ville, which was the town hall, is now the Hotel de la Collectivité. A senator represents the island in Paris. St.
Barthélemy has retained its free port status.
</item 66>

<item 67>
John Wayne Airport
All three terminals, A, B and C, are within the same Thomas F. Riley building and security screened passengers can move "airside" between all terminal areas.
Security screening lanes exist in all three terminals adjacent to check in. All security screening areas also have a "fast track" lane for first class and elite
frequent fliers along with full TSA Pre Check availability based on TSA defined schedules. Switching between terminals indoors before security "landside" is
also possible, the check in counter areas between all three terminals have connecting walkways to allow access between all terminals. Complimentary Wi-Fi is
provided in all three terminals.
</item 67>

<item 68>
Barney Miller
Barney Miller is an American sitcom set in a New York City Police Department police station on East 6th St in Greenwich Village. The series was broadcast from
January 23, 1975, to May 20, 1982, on ABC. It was created by Danny Arnold and Theodore J. Flicker. Noam Pitlik directed the majority of the episodes.
</item 68>

<item 69>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2017, the city's estimated population was
309,180. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.6 million
residents.
</item 69>

<item 70>
Vaughan Mills Terminal
Vaughan Mills Terminal is a transit terminal in York Region, Ontario, Canada, at 1 Bass Pro Mills Drive, near the northeast corridor of Vaughan Mills and the
intersection of Rutherford Road and Jane Street in Vaughan, Ontario. As of 2017, oneRide ticket machines are installed at this terminal.
</item 70>

<item 71>
WEKL
WEKL, known on-air as "102.3 K-Love", is a Contemporary Christian radio station in the United States, licensed by the Federal Communications Commission (FCC) to
Augusta, Georgia, broadcasting on 102.3 MHz with an ERP of 1.5 kW. Its studios are located at the Augusta Corporate Center with the market’s other iHeartMedia
owned sister stations in Augusta, and the transmitter is located in Augusta near Fort Gordon.
</item 71>

<item 72>
Philadelphia
Philadelphia is also a major hub for Greyhound Lines, which operates 24-hour service to points east of the Mississippi River. Most of Greyhound's services in
Philadelphia operate to/from the Philadelphia Greyhound Terminal, located at 1001 Filbert Street in Center City Philadelphia. In 2006, the Philadelphia
Greyhound Terminal was the second busiest Greyhound terminal in the United States, after the Port Authority Bus Terminal in New York. Besides Greyhound, six
other bus operators provide service to the Center City Greyhound terminal: Bieber Tourways, Capitol Trailways, Martz Trailways, Peter Pan Bus Lines, Susquehanna
Trailways, and the bus division for New Jersey Transit. Other services include Megabus and Bolt Bus.
</item 72>

<item 73>
WEBZ
WEBZ is a commercial Urban Adult Contemporary radio station located in Mexico Beach, Florida (Panama City metro). Owned by iHeartMedia, the station broadcasts
at 99.3 MHz. WEBZ airs an Urban Adult Contemporary format branded as "99-3 The Beat".
</item 73>

<item 74>
Saint Barthélemy
Among the notable structures in the town are the three forts built by the Swedes for defense purposes. One of these forts, known as Fort Oscar (formerly Gustav
Adolph), which overlooks the sea is located on the far side of La Pointe. However, the ruins have been replaced by a modern military building which now houses
the local gendarmerie. The other fort known as Fort Karl now presents a very few ruins. The third fort built by the Swedes is the Fort Gustav, which is also
seen in ruins strewn around the weather station and the Light House. The fort built in 1787 over a hill slope has ruins of ramparts, guardhouse, munitions
depot, wood-burning oven and so forth.
</item 74>

<item 75>
Elephant Butte, New Mexico
Elephant Butte is a city in Sierra County, New Mexico, United States, near Elephant Butte Reservoir and State Park. The population was 1,390 at the 2000 census.
</item 75>

<item 76>
Ammerud
Ammerud is a part of Grorud Borough in Oslo, Norway known for its large Le Corbusier style housing blocks. The borough administration is located here.
</item 76>

<item 77>
WMEZ
WMEZ is a soft rock radio station in the Pensacola, Florida, market owned by Cumulus Media Inc. through licensee Cumulus Licensing LLC. It broadcasts an adult
contemporary format using the name "Today's Soft Rock 94.1" on FM frequency 94.1 MHz. Its studios are in Pensacola and its transmitter is near Robertsdale,
Alabama.
</item 77>

<item 78>
Area code 404
Area code 404 of the North American Numbering Plan (NANP) identifies a numbering plan area (NPA) that covers Atlanta, Georgia and its closest suburbs, roughly
the area encircled by Interstate 285. It is an enclave area code, completely surrounded by area code 770, which serves most of Atlanta's suburbs. Both 404 and
770 are overlaid by area codes 678 and 470.
</item 78>

<item 79>
Naval Auxiliary Landing Field San Clemente Island
Naval Auxiliary Landing Field (NALF) San Clemente Island , also known as Frederick Sherman Field, is a military airport located on San Clemente Island, in Los
Angeles County, California, USA. It has been owned by the United States Navy since 1937, but came into its current importance during the past decade. It is the
Navy's only remaining live fire range. San Clemente is the southernmost Channel Island, covering 57 square miles (150 km²). The island is approximately 21 nmi
(39 km) long and is 4.5 nmi (8 km) across at its widest point. It lies 55 nmi (102 km) south of Long Beach and 68 nmi (130 km) west of San Diego, California.
</item 79>

<item 80>
Riverside Plaza
Riverside Plaza is a modernist and brutalist apartment complex designed by Ralph Rapson that opened in Minneapolis, Minnesota in 1973. Situated on the edge of
downtown Minneapolis in the Cedar-Riverside neighborhood, and next to both the University of Minnesota's West Bank and Augsburg University, the site contains
the 39-story McKnight Building, the tallest structure outside of the city's central business district. Initially known as Cedar Square West, exterior shots of
the complex were featured on television as the residence of Mary Richards in sixth and seventh seasons of "The Mary Tyler Moore Show".
</item 80>

<item 81>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2016, the city's estimated population was
304,442. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.52 million
residents.
</item 81>

<item 82>
Petrie Airfield
Petrie Airfield was a World War II military airfield located just to the south of the North Pine River in Petrie, Queensland, Australia. After the war, the
airfield was dismantled and the area is now part of the urban area of Petrie-Strathpine.
</item 82>

<item 83>
Central Bus Station Thiruvananthapuram
Central Bus Station (CBS), also called Thampanoor Bus Station, is a bus station in Thiruvananthapuram, Kerala, India. It is located opposite the Trivandrum
Central Railway station at Thampanoor.It has an area of 7.41 acres serving the buses traveling on all routes in Kerala and other inter-state destinations such
as Nagercoil, Kanyakumari, Chennai, Bangalore etc.It is also the headquarters of the Kerala State Road Transport Corporation (KSRTC).
</item 83>

<item 84>
Fox Sports West and Prime Ticket
Fox Sports West and Prime Ticket are American regional sports networks owned by The Walt Disney Company, and operate as Fox Sports Networks affiliates. The
channels broadcast regional coverage of professional and collegiate sports events in California, focusing primarily on professional sports teams based in the
Greater Los Angeles area. Fox Sports West and Prime Ticket maintain general offices and studios based at the Staples Center in Downtown Los Angeles.
</item 84>

<item 85>
WGSX
WGSX (104.3 FM) is a radio station licensed to Lynn Haven, Florida, United States. The station serves the Panama City area. The station is owned by Horizon
Broadcasting Company, Inc.
</item 85>

<item 86>
Eureka Marsh
Eureka Marsh ("previously known as Palco Marsh") is an area adjacent to Humboldt Bay on the coast of the Pacific Ocean in Humboldt County, California.
</item 86>

<item 87>
Palus Epidemiarum
Palus Epidemiarum (Latin for "Marsh of Epidemics") is a small lunar mare in the southwestern part of the Moon's near side. It lies to the southwest of Mare
Nubium, and southeast of Mare Humorum. This feature forms a rough band of lava-flooded terrain that runs generally west–east, with a northward extension near
the western end.
</item 87>

<item 88>
Franklin County Regional Airport
Franklin County Regional Airport , formerly known as Chambersburg Municipal Airport, is a general aviation airport located three miles (5 km) north of the
Borough of Chambersburg, in Franklin County, Pennsylvania, USA. The airport is situated approximately 45 miles southwest of Harrisburg.
</item 88>

<item 89>
Strausberg Stadt station
Strausberg Stadt is a railway station in the city of Strausberg in Brandenburg. Located on the Strausberg–Strausberg Nord line, it is served by the S-Bahn line
.
</item 89>

<item 90>
Santa Monica, California
Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail.
Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy
organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for
bicycle infrastructure and programming in Los Angeles County.[citation needed]
</item 90>

<item 91>
Stockholm Arlanda Airport
Stockholm Arlanda Airport (IATA: ARN, ICAO: ESSA), is an international airport located in the Sigtuna Municipality of Sweden, near the town of Märsta, 37
kilometres (23 mi) north of Stockholm and nearly 40 kilometres (25 mi) south - east of Uppsala. The airport is located within Stockholm County and the province
of Uppland. It is the largest airport in Sweden and the third - largest airport in the Nordic countries. The airport is the major gateway to international air
travel for large parts of Sweden. Arlanda Airport was used by close to 27 million passengers in 2017, with 21.2 million international passengers and 5.5 million
domestic.
</item 91>

<item 92>
Gillette Stadium
Gillette Stadium is a stadium located in Foxborough, Massachusetts, 28 miles (45 km) southwest of downtown Boston and 20 miles (32 km) northeast of downtown
Providence, Rhode Island. It serves as the home stadium and administrative offices for both the NFL's New England Patriots football franchise and MLS's New
England Revolution soccer team. In 2012, it also became the home stadium for the football program of the University of Massachusetts (UMass), while on - campus
Warren McGuirk Alumni Stadium was undergoing renovations. Gillette will continue to host higher attended home games.
</item 92>

<item 93>
Fremont Municipal Airport (Michigan)
Fremont Municipal Airport is a city-owned public-use airport located three nautical miles (6 km) southwest of the central business district of Fremont, a city
in Newaygo County, Michigan, United States. The airport in uncontrolled, and is used for general aviation purposes. Additionally, skydiving and ultralight
activity is conducted at the field. It is included in the Federal Aviation Administration (FAA) National Plan of Integrated Airport Systems for 2017–2021, in
which it is categorized as a local general aviation facility.
</item 93>

<item 94>
Bozeman, Montana
Bozeman is a city in and the seat of Gallatin County, Montana, United States. Located in southwest Montana, the 2010 census put Bozeman's population at 37,280
and by 2016 the population rose to 45,250, making it the fourth largest city in Montana. It is the principal city of the Bozeman, MT Micropolitan Statistical
Area, consisting of all of Gallatin County with a population of 97,304. It is the largest Micropolitan Statistical Area in Montana and is the third largest of
all of Montana's statistical areas.The city is named after John M. Bozeman who established the Bozeman Trail and was a founder of the town in August 1864. The
town became incorporated in April 1883 with a city council form of government and in January 1922 transitioned to its current city manager/city commission form
of government. Bozeman was elected an All-America City in 2001 by the National Civic League.Bozeman is home to Montana State University. The local newspaper is
the Bozeman Daily Chronicle, and the city is served by Bozeman Yellowstone International Airport.
</item 94>

<item 95>
Seaport Centre
Seaport Centre is a high-tech business park located in Redwood City, California, United States, and as of 2007 is one of the largest biotechnology research
complexes in the San Francisco Bay Area.
</item 95>

<item 96>
European Space Operations Centre
The European Space Operations Centre (ESOC) serves as the main mission control centre for the European Space Agency (ESA) and is located in Darmstadt, Germany.
ESOC's primary function is the operation of unmanned spacecraft on behalf of ESA and the launch and early orbit phases (LEOP) of ESA and third-party missions.
The Centre is also responsible for a range of operations-related activities within ESA and in cooperation with ESA's industry and international partners,
including ground systems engineering, software development, flight dynamics and navigation, development of mission control tools and techniques and space debris
studies.
</item 96>

<item 97>
Branford Price Millar Library
The Branford Price Millar Library is the library of Portland State University (PSU) in Portland, Oregon, United States. Built in 1968, the academic library was
doubled in size in 1991 and houses over 1 million volumes. The five-story building is located on the school's campus on the South Park Blocks in Downtown
Portland and is the largest academic library in the Portland area.
</item 97>

<item 98>
Poplar Beach Resort Water Aerodrome
Poplar Beach Resort Water Aerodrome, , was located adjacent to Poplar Beach, British Columbia, Canada. The airport was listed as abandoned in the 15 March 2007
Canada Flight Supplement.
</item 98>

<item 99>
Alvarado Transportation Center
The Alvarado Transportation Center (ATC) is a multimodal transit hub located at 100 1st Street SW in Downtown Albuquerque, New Mexico. The complex was built as
a hub for Albuquerque's regional transit system and as a replacement for Albuquerque's previous bus depot and train station. The center serves ABQ RIDE, Amtrak,
Greyhound Lines, and the New Mexico Rail Runner Express commuter rail line.
</item 99>

<item 100>
Put-in-Bay Airport
Put-in-Bay Airport is a public airport located in Put-in-Bay on South Bass Island in Ottawa County, Ohio, United States. The approach to Runway 21 is
complicated by Perry's Victory and International Peace Memorial, which is almost exactly in line with the runway. The airport is located in the center of the
southern half of the island.
</item 100>
=== END ITEM id=f8238a551a4e7fad ===
