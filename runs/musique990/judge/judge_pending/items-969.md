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

This file has 5 items.

=== ITEM id=204f6dbf4f713753 ===
Gold sentences and facts:
Sentence 0: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 0.0: Sony Music Entertainment Inc. is also known as Sony Music or SME.
  Fact 0.1: Sony Music Entertainment Inc. is an American music corporation.
  Fact 0.2: Sony Music Entertainment Inc. is managed and operated by Sony Corporation of America (SCA).
  Fact 0.3: Sony Corporation of America (SCA) is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 0.4: The enterprise was first founded in 1929 as American Record Corporation (ARC).
  Fact 0.5: In 1938 the enterprise was renamed Columbia Recording Corporation.
  Fact 0.6: The 1938 renaming followed ARC's acquisition by CBS.
  Fact 0.7: In 1966 the company was reorganized to become CBS Records.
  Fact 0.8: In 1987 Sony Corporation of Japan bought the company.
  Fact 0.9: In 1991 Sony Corporation of Japan renamed the company SME.
  Fact 0.10: Sony Music Entertainment is the world's second largest recorded music company.
  Fact 0.11: Universal Music Group is the world's largest recorded music company.
Sentence 1: Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail. Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for bicycle infrastructure and programming in Los Angeles County.[citation needed]
  Fact 1.0: Santa Monica has a bike action plan.
  Fact 1.1: Santa Monica recently launched a bicycle sharing system in November 2015.
  Fact 1.2: The Marvin Braude Bike Trail traverses Santa Monica.
  Fact 1.3: Santa Monica has received the Bicycle Friendly Community Award from the League of American Bicyclists.
  Fact 1.4: Santa Monica received the Bronze level of the Bicycle Friendly Community Award in 2009.
  Fact 1.5: Santa Monica received the Silver level of the Bicycle Friendly Community Award in 2013.
  Fact 1.6: Santa Monica Spoke is a local bicycle advocacy organization.
  Fact 1.7: Santa Monica Spoke is a local chapter of the Los Angeles County Bicycle Coalition.
  Fact 1.8: Santa Monica is thought to be one of the leaders for bicycle infrastructure and programming in Los Angeles County.
Sentence 2: Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without any variation.
  Fact 2.0: Four songs were included as bonus tracks to the single release of 'Vilaiyaadu Mankatha'.
  Fact 2.1: All four songs were part of earlier soundtracks by Yuvan Shankar Raja.
  Fact 2.2: All four songs were marketed by Sony Music Entertainment.
  Fact 2.3: 'Dia Dia Dole' was performed by Suchitra for the film 'Avan Ivan'.
  Fact 2.4: 'Goa' is from the same-titled film and features vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy.
  Fact 2.5: 'Yogi Yogi Thaan' is from 'Yogi' and is sung by Blaaze and Neha Bhasin.
  Fact 2.6: The title track of 'Theeradha Vilaiyattu Pillai' is rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith.
  Fact 2.7: The four songs were added in their original composition without any variation.
Sentence 3: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 3.0: The Right Stuff Records is a reissue record label.
  Fact 3.1: The Right Stuff Records was part of EMI.
  Fact 3.2: EMI is now owned by Universal Music Group.
  Fact 3.3: The Right Stuff Records is based out of Santa Monica, California.

Retrieved items:
<item 1>
Badureliya Sports Club
Badureliya Sports Club is a first-class cricket team in Sri Lanka. It plays its home matches at Surrey Village Cricket Ground, Maggona.
</item 1>

<item 2>
Avani, Kolar
Avani is a small village in Mulabaagilu taluk, Kolara district in Karnataka, India, about ten miles from Kolar Gold Fields. The village is located at 32 km from
Kolara, the district centre and 13 km from Mulabaagilu, the Taluk headquarters. It is a popular location for rock climbing.
</item 2>

<item 3>
Manoj Bhargava
Manoj Bhargava is an Indian American businessman and philanthropist. He is the founder and CEO of Innovations Ventures LLC (dba Living Essentials LLC), the
company known for producing the 5 - hour Energy drink. By 2012 the brand had grown to do an estimated $1 billion in sales. In 2015, Bhargava pledged 99% of his
net worth to improving the well - being of the world's less fortunate.
</item 3>

<item 4>
Lime Kiln Valley AVA
The Lime Kiln Valley AVA is an American Viticultural Area located in the larger Cienega Valley AVA in San Benito County, California. This appellation spans and
was granted AVA status in 1982. The soil in the region is composed of foundations of limestone and dolomite with sandy, gravelly loam above. The area has a wide
diurnal temperature variation of up to , with daytime temperatures in to range during the summer growing seasons. The AVA is home to old vine Mourvedre
plantings.
</item 4>

<item 5>
Biltmore Records
Biltmore Records was a United States based record label active from 1949 through 1951. The label was headquartered in New York City. Biltmore Records were often
reissues of recordings no longer in the catalogues of other labels. When RCA Victor found out that Biltmore were making unauthorized reissues of material
originally recorded by Victor, they sued Biltmore, putting Biltmore out of business.
</item 5>

<item 6>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 6>

<item 7>
Vijayawada
Vijayawada is a city in the Andhra Pradesh Capital Region, on the banks of River Krishna in Krishna district of the Indian state of Andhra Pradesh. The city is
the third most densely populated in the urban population of built - up areas in the world. Vijayawada is classified as a Y - grade city as per the Sixth Central
Pay Commission. Vijayawada is the commercial headquarters of Andhra Pradesh. It was recognised as a ``Global City of the Future ''by McKinsey Quarterly, which
expected an increase to GDP of $17 billion by 2025.
</item 7>

<item 8>
India Post
India Post A typical Indian Post office in Tamil Nadu Native name India Post भारतीय डाक Type Department under Ministry of Communications of Government of India
Industry Postal services, courier Founded 1 April 1854; 164 years ago (1854 - 04 - 01) Headquarters Dak Bhawan, Sansad Marg, New Delhi - 110001 Number of
locations 155,015 Key people Ananta Narayan Nanda, IPoS, Secretary, Department of Posts & Chairperson, Postal Services Board Director General, Postal Services
Services Letter post, parcel service, EMS, delivery, freight forwarding, third - party logistics, deposit account Revenue ₹129.39 billion (US $1.8 billion)
(2016) Net income ₹- 60.07 billion (US $− 840 million) (2016) Number of employees 448,840 (As of 31 March 2016) Website www.indiapost.gov.in
</item 8>

<item 9>
Linndale, Ohio
Linndale is the smallest village in Cuyahoga County, Ohio, United States. It is landlocked, surrounded by the cities of Cleveland and Brooklyn. According to the
2010 census, the village achieved the second highest growth rate in Cuyahoga County: 53% as the population increased from 117 to 179, although the last house
was built in 1968 and there are only 37 residential addresses.
</item 9>

<item 10>
Munyonyo
Munyonyo is an area on the northern shores of Lake Victoria and part of the metropolitan area of Kampala, in Makindye Division. Kampala is the capital and
largest city of Uganda.
</item 10>

<item 11>
Dimuthu Bandara Abayakoon
Dimuthu Bandara Abayakoon (born September 6, 1971) is a Sri Lankan politician, belonging to the Janatha Vimukthi Peramuna. In the 2004 election he was elected
as a representative of Kandy District in the Parliament of Sri Lanka, standing as a United People's Freedom Alliance candidate. He resides in Kandy.
</item 11>

<item 12>
Kathmandu
Kathmandu is located in the northwestern part of the Kathmandu Valley to the north of the Bagmati River and covers an area of 50.67 km2 (19.56 sq mi). The
average elevation is 1,400 metres (4,600 ft) above sea level. The city is directly bounded by several other municipalities of the Kathmandu valley: south of the
Bagmati by Lalitpur Sub-Metropolitan City (Patan) with which it today forms one urban area surrounded by a ring road, to the southwest by Kirtipur Municipality
and to the east by Madyapur Thimi Municipality. To the north the urban area extends into several Village Development Committees. However, the urban
agglomeration extends well beyond the neighboring municipalities, e. g. to Bhaktapur and just about covers the entire Kathmandu valley.
</item 12>

<item 13>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 13>

<item 14>
Cork (city)
Cork City is at the heart of industry in the south of Ireland. Its main area of industry is pharmaceuticals, with Pfizer Inc. and Swiss company Novartis being
big employers in the region. The most famous product of the Cork pharmaceutical industry is Viagra. Cork is also the European headquarters of Apple Inc. where
over 3,000 staff are involved in manufacturing, R&D and customer support. Logitech and EMC Corporation are also important IT employers in the area. Three
hospitals are also among the top ten employers in the city (see table below).
</item 14>

<item 15>
Ranipet
Ranipet also known as Ranipettai (lit. Queen's colony) is a suburb town and industrial hub of Vellore city in the state of Tamil Nadu in southern India. It is a
medium-sized community located about 20 kilometers from the Vellore city center (from Vellore Fort) and also Ranipet is a part of vellore metropolitan area and
100 kilometers from Chennai, the fourth largest urban area in India. It is a major industrial town located on NH 4 Chennai-Bangalore highway.
</item 15>

<item 16>
Cannondale Bicycle Corporation
The Cannondale Bicycle Corporation is an American division of Canadian conglomerate Dorel Industries that supplies bicycles. It is headquartered in Wilton,
Connecticut with manufacturing and assembly facilities in China.
</item 16>

<item 17>
Kipling GO Station
Kipling GO Station is a GO Transit railway station along the Milton line rail corridor in the Greater Toronto Area, Ontario, Canada. It is located at 27 St.
Albans Road in the Islington-City Centre West neighbourhood of Toronto (formerly Etobicoke), near Dundas Street. It is connected to the TTC's Kipling station on
the Bloor-Danforth subway line which is right underneath it.
</item 17>

<item 18>
Santa Monica, California
Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail.
Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy
organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for
bicycle infrastructure and programming in Los Angeles County.[citation needed]
</item 18>

<item 19>
Dell
Dell was listed at number 51 in the Fortune 500 list, until 2014. After going private in 2013, the newly confidential nature of its financial information
prevents the company from being ranked by Fortune. In 2014 it was the third largest PC vendor in the world after Lenovo and HP. Dell is currently the #1 shipper
of PC monitors in the world. Dell is the sixth largest company in Texas by total revenue, according to Fortune magazine. It is the second largest non-oil
company in Texas – behind AT&T – and the largest company in the Greater Austin area. It was a publicly traded company (NASDAQ: DELL), as well as a component of
the NASDAQ-100 and S&P 500, until it was taken private in a leveraged buyout which closed on October 30, 2013.
</item 19>

<item 20>
Yala National Park
Yala (යාල) National Park is the most visited and second largest national park in Sri Lanka, bordering the Indian Ocean. The park consists of five blocks, two of
which are now open to the public, and also adjoining parks. The blocks have individual names such as, Ruhuna National Park (Block 1), and Kumana National Park
or 'Yala East' for the adjoining area. It is situated in the southeast region of the country, and lies in Southern Province and Uva Province. The park covers
979 square kilometres (378 sq mi) and is located about 300 kilometres (190 mi) from Colombo. Yala was designated as a wildlife sanctuary in 1900, and, along
with Wilpattu was one of the first two national parks in Sri Lanka, having been designated in 1938. The park is best known for its variety of wild animals. It
is important for the conservation of Sri Lankan elephants, Sri Lankan leopards and aquatic birds.
</item 20>

<item 21>
North Rajupalem
North Rajupalem is a major village in Kodavalur mandal, Nellore district, Andhra Pradesh, India. North Rajupalem (NRP) is developed industrially,
agriculturally. It is one of the major educational hubs in Kodavlur mandal. It is located 12 km from district headquarters Nellore.
</item 21>

<item 22>
Bike, Ethiopia
Bike () is a town in central Ethiopia of the Somali Region in the Shinile Zone. It is located 72 km west of Shinile. The town is located on the main railway
between Djibouti City and Addis Ababa.
</item 22>

<item 23>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 23>

<item 24>
Tamil Nadu State Election Commission
Tamil Nadu State Election Commission தமிழ்நாடு மாநில தேர்தல் ஆணையம் Agency overview Formed 15 July 1994 Jurisdiction Tamil Nadu Local Bodies Headquarters
Chennai Minister responsible Thiru S.P. Velumani, Minister for Municipal Administration, Rural Development, Panchayats and Panchayat Unions, Poverty Alleviation
Programmes, Rural Indebtedness, Urban and Rural Water Supply, Implementation of Special Programme Agency executives Mr. Malik Feroz Khan, I.A.S, (R), Tamil Nadu
State Election Commissioner T.S. Rajasekar, I.A.S.,, Secretary Website (1)
</item 24>

<item 25>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Farnham, Surrey, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 25>

<item 26>
Central Bus Station Thiruvananthapuram
Central Bus Station (CBS), also called Thampanoor Bus Station, is a bus station in Thiruvananthapuram, Kerala, India. It is located opposite the Trivandrum
Central Railway station at Thampanoor.It has an area of 7.41 acres serving the buses traveling on all routes in Kerala and other inter-state destinations such
as Nagercoil, Kanyakumari, Chennai, Bangalore etc.It is also the headquarters of the Kerala State Road Transport Corporation (KSRTC).
</item 26>

<item 27>
Alamnagar
Alamnagar (community development block) is one of the administrative divisions of Madhepura district in the Indian state of Bihar. The block headquarters are
located at a distance of 58 km from the district headquarters, namely, Madhepura. The name of Alamnagar is named for Shah Alamgir.
</item 27>

<item 28>
Kathmandu
Kathmandu(/ˌkɑːtmɑːnˈduː/; Nepali pronunciation: [kɑʈʰmɑɳɖu]) is the capital and largest municipality of Nepal. It also hosts the headquarters of the South
Asian Association for Regional Cooperation (SAARC). It is the only city of Nepal with the administrative status of Mahanagar (Metropolitan City), as compared to
Upa-Mahanagar (Sub-Metropolitan City) or Nagar (City). Kathmandu is the core of Nepal's largest urban agglomeration located in the Kathmandu Valley consisting
of Lalitpur, Kirtipur, Madhyapur Thimi, Bhaktapur and a number of smaller communities. Kathmandu is also known informally as "KTM" or the "tri-city". According
to the 2011 census, Kathmandu Metropolitan City has a population of 975,453 and measures 49.45 km2 (19.09 sq mi).
</item 28>

<item 29>
Madhusudan Mancha
Madhusudan Mancha is an auditorium in Dhakuria, Kolkata, West Bengal, India. It is named after Bengali poet Michael Madhusudan Dutt. This is controlled and
managed by the Information and Cultural Affairs Department, Government of West Bengal. This auditorium is regularly used for theatres. This auditorium is
inaugurated on 12 October 1995 by Jyoti Basu, Chief Minister of West Bengal at that time.
</item 29>

<item 30>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 30>

<item 31>
Thiruvalluvar College of Engineering and Technology
Thiruvalluvar College of Engineering and Technology or popularly known as TCET, located in Vandavasi, Tamil Nadu, India is a private educational institution in
India.
</item 31>

<item 32>
Nassau Valley Vineyards
Nassau Valley Vineyards was the first winery in the state of Delaware in the United States, and is currently the largest in the state. When jazz singer Peggy
Raley decided to open a winery in Delaware, she first had to get the local state legislature to pass a law allowing wineries in the state. By 1991 she drafted
the necessary legislation, and she obtained a license and opened the vineyard in 1993. Until October 2007, when Pizzadili Winery opened, it was the first and
only winery in the state. There are eight acres of property at the site, and it caters to the beach-bound tourist traffic in the area.
</item 32>

<item 33>
Thirukkanur
Thirukkanur is a village in the union territory of Puducherry, India. It one of 16 villages located in Mannadipet commune panchayat of the Villianur taluk. It
is bordered by the state of Tamil Nadu both to the east and west.
</item 33>

<item 34>
Kokkuthoduvai
Kokkuthoduvai or Kokkuththoduvai (pronounced Kokkuth-thodu-vai) is a Town in the Mullaitivu District, Sri Lanka. Some say it translates to
'a-place-where-you-can-touch-the-Egret'. It is located about 30 km South-east of the District capital Mullaitivu. It is a coastal town, located next to Kokkilai
lagoon.
</item 34>

<item 35>
Kuthenkully
Kuthenkully or Kuthenkuli is a village in Tamil Nadu, India. It is in the Radhapuram taluk of Tirunelveli district. It gets its name from "kuthen" which means
the Hindu god Shiva who does "kazhi nadanam" or cosmic dance.
</item 35>

<item 36>
Malaviya Regional Engineering College
Malaviya Regional Engineering College, Jaipur is one of thirteen premium engineering colleges in India that came up with five Indian Institute of Technology to
promote quality technical education in India. In 2002, it was renamed to Malaviya National Institute of Technology, Jaipur.
</item 36>

<item 37>
Cochin International Airport
With over 2 million sq ft in area, the airport's Terminal 3 is India's fourth largest terminal. On 18 August 2015, Cochin International Airport became the
world's first fully solar powered airport with the inauguration of a dedicated solar plant.
</item 37>

<item 38>
American Thermos Bottle Company Laurel Hill Plant
The American Thermos Bottle Company Laurel Hill Plant, located in the Laurel Hill section of Norwich, Connecticut, in the United States, includes 11
contributing buildings and two other contributing structures. The original plant was built during 1912–13 and used a historic Italianate house as a company
office building. The plant was the primary factory where Thermos brand vacuum flask bottles were manufactured from 1913 to 1984. The plant is historically
significant to its connection to the Thermos Company and the history of Norwich. The complex is architecturally significant because it displays the adaptive use
of industrial mill design to new industry. It was added to the National Register of Historic Places in 1989.
</item 38>

<item 39>
Pune
Pune (Marathi pronunciation: (puɳe); English: / ˈpuːnə /;), formerly spelled Poona (1857 -- 1978), is the second largest city in the Indian state of
Maharashtra, after Mumbai. It is the ninth most populous city in the country with an estimated population of 3.13 million. Along with its industrial twin Pimpri
- Chinchwad as well as the three cantonment towns of Pune, Khadki and Dehu Road, Pune forms the urban core of the eponymous Pune Metropolitan Region (PMR).
According to the 2011 census, the urban area has a combined population of 5.05 million while the population of the metropolitan region is estimated at 7.27
million. Situated 560 metres (1,837 feet) above sea level on the Deccan plateau on the right bank of the Mutha river, Pune is also the administrative
headquarters of its namesake district. In the 18th century, the city was the seat of the Peshwas, the prime ministers of the Maratha Empire and so was one of
the most important political centres on the Indian subcontinent.
</item 39>

<item 40>
New Delhi
New Delhi has one of India's largest bus transport systems. Buses are operated by the state-owned Delhi Transport Corporation (DTC), which owns largest fleet of
compressed natural gas (CNG)-fueled buses in the world. Personal vehicles especially cars also form a major chunk of vehicles plying on New Delhi roads. New
Delhi has the highest number of registered cars compared to any other metropolitan city in India. Taxis and Auto Rickshaws also ply on New Delhi roads in large
numbers. New Delhi has one of the highest road density in India.
</item 40>

<item 41>
Vilaiyaadu Mankatha
Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and
were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film
featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the
title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without
any variation.
</item 41>

<item 42>
Hyderabad
Hyderabad's role in the pearl trade has given it the name "City of Pearls" and up until the 18th century, the city was also the only global trading centre for
large diamonds. Industrialisation began under the Nizams in the late 19th century, helped by railway expansion that connected the city with major ports. From
the 1950s to the 1970s, Indian enterprises, such as Bharat Heavy Electricals Limited (BHEL), Nuclear Fuel Complex (NFC), National Mineral Development
Corporation (NMDC), Bharat Electronics (BEL), Electronics Corporation of India Limited (ECIL), Defence Research and Development Organisation (DRDO), Hindustan
Aeronautics Limited (HAL), Centre for Cellular and Molecular Biology (CCMB), Centre for DNA Fingerprinting and Diagnostics (CDFD), State Bank of Hyderabad (SBH)
and Andhra Bank (AB) were established in the city. The city is home to Hyderabad Securities formerly known as Hyderabad Stock Exchange (HSE), and houses the
regional office of the Securities and Exchange Board of India (SEBI).
</item 42>

<item 43>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 43>

<item 44>
Hyderabad
Although the city is not particularly noted for theatre and drama, the state government promotes theatre with multiple programmes and festivals in such venues
as the Ravindra Bharati, Shilpakala Vedika and Lalithakala Thoranam. Although not a purely music oriented event, Numaish, a popular annual exhibition of local
and national consumer products, does feature some musical performances. The city is home to the Telugu film industry, popularly known as Tollywood and as of
2012[update], produces the second largest number of films in India behind Bollywood. Films in the local Hyderabadi dialect are also produced and have been
gaining popularity since 2005. The city has also hosted international film festivals such as the International Children's Film Festival and the Hyderabad
International Film Festival. In 2005, Guinness World Records declared Ramoji Film City to be the world's largest film studio.
</item 44>

<item 45>
Koothanur
Koothanur is a town situated in the Tiruvarur district of Tamil Nadu, India. The town is located at a distance of 25 kilometres from Tiruvarur. A temple for
Saraswati, the Hindu goddess of learning is situated in this place. Koothanur is the only temple in Tamil Nadu for the goddess Saraswati. Saraswati is
considered as the goddess of knowledge so people believe that if they worship this deity they will become good in knowledge.
</item 45>

<item 46>
CKVI-FM
CKVI-FM is a Canadian community radio station, owned and operated by Kingston Collegiate and Vocational Institute in Kingston, Ontario. The station broadcasts
at 91.9 on the FM dial, and uses the on-air brand "The Cave". CKVI was the first high school radio station to be granted a broadcasting license by the CRTC.
</item 46>

<item 47>
Ashoka Chakra (military decoration)
List of award recipients, showing the year Year Recipient Refs. 2018 Jyoti Prakash Nirala # 2016 Hangpan Dada # 2015 Mohan Goswami # 2014 Mukund Varadarajan #
2014 Neeraj Kumar Singh # 2013 K. Prasad Babu # 2012 Navdeep Singh # 2011 Laishram Jyotin Singh # Rajesh Kumar # D. Sreeram Kumar 2009 Mohit Sharma # 2009
Bahadur Singh Bohra # 2009 Hemant Karkare # 2009 Vijay Salaskar # 2009 Ashok Kamte # 2009 Tukaram Omble # 2009 Gajender Singh Bisht # 2009 Sandeep Unnikrishnan
# 2009 Mohan Chand Sharma # 2009 Jojan Thomas # 2009 R.P. Diengdoh # 2009 Pramod Kumar Satapathy # 2008 Dinesh Raghu Raman # 2007 Radhakrishnan Nair Harshan #
2007 Chuni Lal # 2007
</item 47>

<item 48>
LMV
LMV (Lidköping Mekaniska Verkstad) was a mechanical workshop in Lidköping, Sweden. They had plans for automobile production and in 1923 a prototype had been
made. The design was by Åke W Eklund. The car was impressive with its low weight (475 kg) and details well suited for the bad Swedish roads of the time. The car
was powered by a French four-cylinder CIMA engine with a Cozette carburettor. The car proved to be reliable, strong and with high acceleration. The plan was to
have various sub-contractors making the parts for the car and then having the parts assembled at the LMV plant. Via SKF Assar Gabrielsson, later founder of
Volvo, had many contacts with LMV, and it is possible that it was from LMV he got the idea to use several subcontractors.
</item 48>

<item 49>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 49>

<item 50>
Vijay Award for Best Male Playback Singer
The Vijay for Best Male Playback Singer is given by STAR Vijay as part of its annual Vijay Awards ceremony for Tamil (Kollywood) films. The award was first
given in 2007.
</item 50>
=== END ITEM id=204f6dbf4f713753 ===

=== ITEM id=24bb2bf2d715055b ===
Gold sentences and facts:
Sentence 0: The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
  Fact 0.0: The Warsaw Treaty's organization was two-fold.
  Fact 0.1: The Political Consultative Committee of the Warsaw Treaty handled political matters.
  Fact 0.2: The Combined Command of Pact Armed Forces of the Warsaw Treaty controlled the assigned multi-national forces.
  Fact 0.3: The Warsaw Treaty organization had headquarters in Warsaw, Poland.
  Fact 0.4: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization commands and controls all the military forces of the member countries.
  Fact 0.5: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Minister of Defense of the USSR.
  Fact 0.6: The Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR.
  Fact 0.7: Although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
Sentence 1: The Polish nobility enjoyed many rights that were not available to the noble classes of other countries and, typically, each new monarch conceded them further privileges. Those privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth. Despite having a king, Poland was called the nobility's Commonwealth because the king was elected by all interested members of hereditary nobility and Poland was considered to be the property of this class, not of the king or the ruling dynasty. This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal dynasty (first the Piasts, then the Jagiellons), and the selection by the nobility of the Polish king from among the dynasty's female-line descendants.
  Fact 1.0: The Polish nobility enjoyed many rights that were not available to the noble classes of other countries.
  Fact 1.1: Each new monarch typically conceded the Polish nobility further privileges.
  Fact 1.2: These privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth.
  Fact 1.3: Poland was called the nobility's Commonwealth despite having a king.
  Fact 1.4: The king of Poland was elected by all interested members of hereditary nobility.
  Fact 1.5: Poland was considered to be the property of the hereditary nobility, not of the king or the ruling dynasty.
  Fact 1.6: This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal dynasty.
  Fact 1.7: The old royal dynasty was first the Piasts, then the Jagiellons.
  Fact 1.8: The nobility selected the Polish king from among the dynasty's female-line descendants.
Sentence 2: At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941 after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
  Fact 2.0: At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states such as British India.
  Fact 2.1: Within days of the start of the war, the independent Dominions of the British Commonwealth joined the Allies: Australia, Canada, New Zealand and South Africa.
  Fact 2.2: After the start of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies.
  Fact 2.3: The Soviet Union first cooperated with Germany in invading Poland while remaining neutral in the Allied-Axis conflict.
  Fact 2.4: The Soviet Union joined the Allies in June 1941 after being invaded by Germany.
  Fact 2.5: The United States provided war materiel and money to the Allies all along.
  Fact 2.6: The United States officially joined the Allies in December 1941 after the Japanese attack on Pearl Harbor.
  Fact 2.7: China had been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937.
  Fact 2.8: China officially joined the Allies in 1941.

Retrieved items:
<item 1>
Member states of NATO
Of the 29 member countries, two are located in North America (Canada and the United States) and 27 are European countries while Turkey is in Eurasia. All
members have militaries, except for Iceland which does not have a typical army (but does, however, have a coast guard and a small unit of civilian specialists
for NATO operations). Three of NATO's members are nuclear weapons states: France, the United Kingdom, and the United States. NATO has 12 original founding
member nation states, and from 18 February 1952 to 6 May 1955, it added three more member nations, and a fourth on 30 May 1982. After the end of the Cold War,
NATO added 13 more member nations (10 former Warsaw Pact members and three former Yugoslav republics) from 12 March 1999 to 5 June 2017.
</item 1>

<item 2>
Warsaw Pact
While the Warsaw Pact was established as a balance of power or counterweight to NATO, there was no direct confrontation between them. Instead, the conflict was
fought on an ideological basis. Both NATO and the Warsaw Pact led to the expansion of military forces and their integration into the respective blocs. The
Warsaw Pact's largest military engagement was Warsaw Pact invasion of Czechoslovakia (with the participation of all Pact nations except Romania and Albania).
The Pact failed to function when the Revolutions of 1989 spread through Eastern Europe, beginning with the Solidarity movement in Poland and its success in June
1989.
</item 2>

<item 3>
Soviet Union–United States relations
The relations between the United States of America and the Union of Soviet Socialist Republics (1922 -- 1991) succeeded the previous relations from 1776 to 1917
and predate today's relations that began in 1992. Full diplomatic relations between the two countries were established late due to mutual hostility. During
World War II, the two countries were briefly allies. At the end of the war, the first signs of post-war mistrust and hostility began to appear between the two
countries, escalating into the Cold War; a period of tense hostile relations, with periods of détente.
</item 3>

<item 4>
Member states of NATO
NATO has added new members seven times since its founding in 1949, and since 2017 NATO has had 29 members. Twelve countries were part of the founding of NATO:
Belgium, Canada, Denmark, France, Iceland, Italy, Luxembourg, the Netherlands, Norway, Portugal, the United Kingdom, and the United States. In 1952, Greece and
Turkey became members of the Alliance, joined later by West Germany (in 1955) and Spain (in 1982). In 1990, with the reunification of Germany, NATO grew to
include the former country of East Germany. Between 1994 and 1997, wider forums for regional cooperation between NATO and its neighbors were set up, including
the Partnership for Peace, the Mediterranean Dialogue initiative and the Euro - Atlantic Partnership Council. In 1997, three former Warsaw Pact countries,
Hungary, the Czech Republic, and Poland, were invited to join NATO. After this fourth enlargement in 1999, the Vilnius group of The Baltics and seven East
European countries formed in May 2000 to cooperate and lobby for further NATO membership.
</item 4>

<item 5>
Warsaw
After World War II, under a Communist regime set up by the conquering Soviets, the "Bricks for Warsaw" campaign was initiated, and large prefabricated housing
projects were erected in Warsaw to address the housing shortage, along with other typical buildings of an Eastern Bloc city, such as the Palace of Culture and
Science, a gift from the Soviet Union. The city resumed its role as the capital of Poland and the country's centre of political and economic life. Many of the
historic streets, buildings, and churches were restored to their original form. In 1980, Warsaw's historic Old Town was inscribed onto UNESCO's World Heritage
list.
</item 5>

<item 6>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 6>

<item 7>
Warsaw Pact
In 1956, following the declaration of the Imre Nagy government of withdrawal of Hungary from the Warsaw Pact, Soviet troops entered the country and removed the
government. Soviet forces crushed the nationwide revolt, leading to the death of an estimated 2,500 Hungarian citizens.
</item 7>

<item 8>
Warsaw Pact
The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces
controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw
Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the
Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of
the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
</item 8>

<item 9>
Warsaw Pact
The strategy behind the formation of the Warsaw Pact was driven by the desire of the Soviet Union to dominate Central and Eastern Europe. This policy was driven
by ideological and geostrategic reasons. Ideologically, the Soviet Union arrogated the right to define socialism and communism and act as the leader of the
global socialist movement. A corollary to this idea was the necessity of intervention if a country appeared to be violating core socialist ideas and Communist
Party functions, which was explicitly stated in the Brezhnev Doctrine. Geostrategic principles also drove the Soviet Union to prevent invasion of its territory
by Western European powers.
</item 9>

<item 10>
Warsaw Pact
In July 1963 the Mongolian People's Republic asked to join the Warsaw Pact under Article 9 of the treaty. For this purpose a special protocol should have been
taken since the text of the treaty applied only to Europe. Due to the emerging Sino-Soviet split, Mongolia remained on observer status. Soviet stationing troops
were agreed to stay in Mongolia from 1966.
</item 10>

<item 11>
Warsaw Pact
On 25 February 1991, the Pact was declared at an end at a meeting of defense and foreign ministers from the remaining member states meeting in Hungary. On 1
July 1991, the Czechoslovak President Václav Havel formally declared an end to the Warsaw Treaty Organization of Friendship, Co-operation, and Mutual Assistance
which had been established in 1955. The USSR itself was dissolved in December 1991.
</item 11>

<item 12>
Allies of World War II
At the start of the war on 1 September 1939, the Allies consisted of France, Poland and the United Kingdom, as well as their dependent states, such as British
India. Within days they were joined by the independent Dominions of the British Commonwealth: Australia, Canada, New Zealand and South Africa. After the start
of the German invasion of North Europe until the Balkan Campaign, the Netherlands, Belgium, Greece, and Yugoslavia joined the Allies. After first having
cooperated with Germany in invading Poland whilst remaining neutral in the Allied - Axis conflict, the Soviet Union perforce joined the Allies in June 1941
after being invaded by Germany. The United States provided war materiel and money all along, and officially joined in December 1941 after the Japanese attack on
Pearl Harbor. China had already been in a prolonged war with Japan since the Marco Polo Bridge Incident of 1937, but officially joined the Allies in 1941.
</item 12>

<item 13>
Warsaw Pact
The eight member countries of the Warsaw Pact pledged the mutual defense of any member who would be attacked. Relations among the treaty signatories were based
upon mutual non-intervention in the internal affairs of the member countries, respect for national sovereignty, and political independence. However, almost all
governments of those member states were indirectly controlled by the Soviet Union.
</item 13>

<item 14>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 14>

<item 15>
Warsaw Pact
The Warsaw Pact (formally, the Treaty of Friendship, Co-operation, and Mutual Assistance, sometimes, informally WarPac, akin in format to NATO) was a collective
defense treaty among Soviet Union and seven Soviet satellite states in Central and Eastern Europe in existence during the Cold War. The Warsaw Pact was the
military complement to the Council for Mutual Economic Assistance (CoMEcon), the regional economic organization for the communist states of Central and Eastern
Europe. The Warsaw Pact was created in reaction to the integration of West Germany into NATO in 1955 per the Paris Pacts of 1954, but it is also considered to
have been motivated by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 15>

<item 16>
Warsaw Pact
For 36 years, NATO and the Warsaw Pact never directly waged war against each other in Europe; the United States and the Soviet Union and their respective allies
implemented strategic policies aimed at the containment of each other in Europe, while working and fighting for influence within the wider Cold War on the
international stage.
</item 16>

<item 17>
Warsaw Pact
Before creation of Warsaw Pact, fearing Germany rearmed, Czechoslovak leadership sought to create security pact with East Germany and Poland. These states
protested strongly against re-militarization of West Germany. The Warsaw Pact was primarily put in place as a consequence of the rearming of West Germany inside
NATO. Soviet leaders, as many European countries in both western and eastern side, feared Germany being once again a military power as a direct threat and
German militarism remained a fresh memory among Soviets and Eastern Europeans. As Soviet Union had already bilateral treaties with all of its eastern
satellites, the Pact has been long considered 'superfluous', and because of the rushed way in which it was conceived, NATO officials labeled it as a 'cardboard
castle'. Previously, in March 1954, the USSR, fearing the restoration of German Militarism in West Germany, requested admission to NATO.
</item 17>

<item 18>
Warsaw Pact
The Warsaw Pact, formally known as the Treaty of Friendship, Cooperation and Mutual Assistance, was a collective defence treaty signed in Warsaw, Poland among
the Soviet Union and seven Soviet satellite states of Central and Eastern Europe during the Cold War. The Warsaw Pact was the military complement to the Council
for Mutual Economic Assistance (CoMEcon), the regional economic organization for the socialist states of Central and Eastern Europe. The Warsaw Pact was created
in reaction to the integration of West Germany into NATO in 1955 per the London and Paris Conferences of 1954, but it is also considered to have been motivated
by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 18>

<item 19>
Warsaw Pact
On 25 February 1991, the Warsaw Pact was declared disbanded at a meeting of defense and foreign ministers from remaining Pact countries meeting in Hungary. On 1
July 1991, in Prague, the Czechoslovak President Václav Havel formally ended the 1955 Warsaw Treaty Organization of Friendship, Cooperation, and Mutual
Assistance and so disestablished the Warsaw Treaty after 36 years of military alliance with the USSR. In fact, the treaty was de facto disbanded in December
1989 during the violent revolution in Romania, which toppled the communist government, without military intervention form other member states. The USSR
disestablished itself in December 1991.
</item 19>

<item 20>
Dissolution of the Soviet Union
The six Warsaw Pact countries of Eastern Europe, while nominally independent, were widely recognized in the international community as the Soviet satellite
states. All had been occupied by the Soviet Red Army in 1945, had Soviet-style socialist states imposed upon them, and had very restricted freedom of action in
either domestic or international affairs. Any moves towards real independence were suppressed by military force – in the Hungarian Revolution of 1956 and the
Prague Spring in 1968. Gorbachev abandoned the oppressive and expensive Brezhnev Doctrine, which mandated intervention in the Warsaw Pact states, in favor of
non-intervention in the internal affairs of allies – jokingly termed the Sinatra Doctrine in a reference to the Frank Sinatra song "My Way".
</item 20>
=== END ITEM id=24bb2bf2d715055b ===

=== ITEM id=931e0c4a0425d797 ===
Gold sentences and facts:
Sentence 0: Born in South Yardley, Birmingham, Foster joined Birmingham City as a junior, making his first team debut at the age of 19 as a full back. For the next three seasons he played occasionally for the first team either at full back or as Trevor Smith's deputy at centre-half, most notably in the first leg of the 1961 Inter-Cities Fairs Cup Final against A.S. Roma. When Smith sustained the injury that resulted in him leaving the club, Foster took over at centre half and kept his place for another couple of seasons. He was used less frequently in his last two years at the club, and spent three months on loan at Crewe Alexandra before making a permanent move to Plymouth Argyle where he ended his Football League career. He went on to play for Chelmsford City and Bromsgrove Rovers, and spent one season as Bromsgrove's assistant manager.
  Fact 0.0: Foster was born in South Yardley, Birmingham.
  Fact 0.1: Foster joined Birmingham City as a junior.
  Fact 0.2: Foster made his first team debut for Birmingham City at the age of 19 as a full back.
  Fact 0.3: For the next three seasons, Foster played occasionally for Birmingham City's first team.
  Fact 0.4: During those seasons, Foster played either at full back or as Trevor Smith's deputy at centre-half.
  Fact 0.5: Foster's most notable such appearance was in the first leg of the 1961 Inter-Cities Fairs Cup Final against A.S. Roma.
  Fact 0.6: Trevor Smith sustained an injury that resulted in him leaving Birmingham City.
  Fact 0.7: Foster took over at centre half after Trevor Smith's injury.
  Fact 0.8: Foster kept his place at centre half for another couple of seasons.
  Fact 0.9: Foster was used less frequently in his last two years at Birmingham City.
  Fact 0.10: Foster spent three months on loan at Crewe Alexandra.
  Fact 0.11: Foster made a permanent move to Plymouth Argyle, where he ended his Football League career.
  Fact 0.12: Foster went on to play for Chelmsford City.
  Fact 0.13: Foster went on to play for Bromsgrove Rovers.
  Fact 0.14: Foster spent one season as Bromsgrove Rovers' assistant manager.
Sentence 1: The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened a silversmith's business after his retirement from the game.
  Fact 1.0: The Trophy was stolen from a display in the shop window of W. Shillcock, a football fitter, in Newton Row, Birmingham.
  Fact 1.1: The Trophy was stolen after the Final.
  Fact 1.2: The Trophy was never recovered, despite a £10 reward.
  Fact 1.3: According to the Police, the Trophy was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning.
  Fact 1.4: Cash was taken from a drawer along with the Trophy.
  Fact 1.5: The cup was replaced by a copy of the original.
  Fact 1.6: The copy was made by Howard Vaughton.
  Fact 1.7: Howard Vaughton is a former Aston Villa player.
  Fact 1.8: Howard Vaughton is an England international.
  Fact 1.9: Howard Vaughton opened a silversmith's business after his retirement from the game.
Sentence 2: Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup 1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final 27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
  Fact 2.0: On 5 November 1887 at Wellington Road, home team Aston Villa had a score of 4-0 in the FA Cup 2nd Round.
  Fact 2.1: On 23 March 1901 at Muntz Street, home team Small Heath had a score of 0-0 in the FA Cup Quarter Final.
  Fact 2.2: On 27 March 1901 at Villa Park, home team Aston Villa had a score of 1-0 in the FA Cup Quarter Final replay.
  Fact 2.3: On 23 May 1963 at St Andrew's, home team Birmingham City had a score of 3-1 in the League Cup Final 1st leg, with attendance 31,850.
  Fact 2.4: On 27 May 1963 at Villa Park, home team Aston Villa had a score of 0-0 in the League Cup Final 2nd leg, with attendance 37,921.
  Fact 2.5: On 27 September 1988 at St Andrew's, home team Birmingham City had a score of 0-2 in the League Cup 2nd Round 1st leg.
  Fact 2.6: On 12 October 1988 at Villa Park, home team Aston Villa had a score of 5-0 in the League Cup 2nd Round 2nd leg.
  Fact 2.7: On 9 November 1988 at Villa Park, home team Aston Villa had a score of 6-0 in the Full Members Cup 1st Round, with attendance 8,324.
  Fact 2.8: On 21 September 1993 at St Andrew's, home team Birmingham City had a score of 0-1 in the League Cup 2nd Round 1st leg, with attendance 27,815.
  Fact 2.9: On 6 October 1993 at Villa Park, home team Aston Villa had a score of 1-0 in the League Cup 2nd Round 2nd leg, with attendance 35,856.
  Fact 2.10: On 1 December 2010 at St Andrew's, home team Birmingham City had a score of 2-1 in the League Cup Quarter Final, with attendance 27,679.
  Fact 2.11: On 22 September 2015 at Villa Park, home team Aston Villa had a score of 1-0 in the League Cup 3rd Round, with attendance 34,442.

Retrieved items:
<item 1>
Malcolm Beard
He spent the vast majority of his playing career at Birmingham City, for whom he made 405 appearances in all competitions. He joined the club as an amateur in
1957 when he left school, and turned professional in May 1959. He also played for Aston Villa and in non-league football for Atherstone Town. He went on to
coach in England and abroad, and was employed as chief scout by Leicester City and Aston Villa. He was capped for England at youth level.
</item 1>

<item 2>
1959 FA Cup Final
1959 FA Cup Final Event 1958 -- 59 FA Cup Nottingham Forest Luton Town Date 2 May 1959 Venue Wembley Stadium, London Referee Jack Clough (Bolton) Attendance
100,000 ← 1958 1960 →
</item 2>

<item 3>
Winston Foster
Born in South Yardley, Birmingham, Foster joined Birmingham City as a junior, making his first team debut at the age of 19 as a full back. For the next three
seasons he played occasionally for the first team either at full back or as Trevor Smith's deputy at centre-half, most notably in the first leg of the 1961
Inter-Cities Fairs Cup Final against A.S. Roma. When Smith sustained the injury that resulted in him leaving the club, Foster took over at centre half and kept
his place for another couple of seasons. He was used less frequently in his last two years at the club, and spent three months on loan at Crewe Alexandra before
making a permanent move to Plymouth Argyle where he ended his Football League career. He went on to play for Chelmsford City and Bromsgrove Rovers, and spent
one season as Bromsgrove's assistant manager.
</item 3>

<item 4>
Second City derby
815 6 October 1993 Villa Park Aston Villa 1 -- 0 League Cup 2nd Round 2nd leg 35,856 1 December 2010 St Andrew's Birmingham City 2 -- 1 League Cup Quarter Final
27,679 22 September 2015 Villa Park Aston Villa 1 -- 0 League Cup 3rd Round 34,442
</item 4>

<item 5>
Second City derby
Date Venue Home team Score Competition Round Attendance 5 November 1887 Wellington Road Aston Villa 4 -- 0 FA Cup 2nd Round 23 March 1901 Muntz Street Small
Heath 0 -- 0 FA Cup Quarter Final 27 March 1901 Villa Park Aston Villa 1 -- 0 FA Cup Quarter Final replay 23 May 1963 St Andrew's Birmingham City 3 -- 1 League
Cup Final 1st leg 31,850 27 May 1963 Villa Park Aston Villa 0 -- 0 League Cup Final 2nd leg 37,921 27 September 1988 St Andrew's Birmingham City 0 -- 2 League
Cup 2nd Round 1st leg 12 October 1988 Villa Park Aston Villa 5 -- 0 League Cup 2nd Round 2nd leg 9 November 1988 Villa Park Aston Villa 6 -- 0 Full Members Cup
1st Round 8,324 21 September 1993 St Andrew's Birmingham City 0 -- 1 League Cup 2nd Round 1st leg 27,
</item 5>

<item 6>
1931 FA Cup Final
The 1931 FA Cup Final was a football match between West Bromwich Albion and Birmingham, played on 25 April 1931 at the original Wembley Stadium in London. The
showpiece event was the final match of the 1930–31 staging of English football's primary cup competition, the Football Association Challenge Cup (better known
as the FA Cup). The match was the 56th FA Cup Final, the ninth to be played at Wembley.
</item 6>

<item 7>
1923 FA Cup Final
The 1923 FA Cup Final was an association football match between Bolton Wanderers and West Ham United on 28 April 1923 at the original Wembley Stadium in London.
The showpiece match of English football's primary cup competition, the Football Association Challenge Cup (better known as the FA Cup), it was the first
football match to be played at Wembley Stadium. King George V was in attendance to present the trophy to the winning team.
</item 7>

<item 8>
1894–95 FA Cup
The Trophy was stolen from a display in the shop window of W. Shillcock (a football fitter) in Newton Row, Birmingham, after the Final and never recovered
despite a £10 reward. According to the Police, it was taken sometime between 21:30 on Wednesday 11 September and 7:30 the following morning, along with cash
from a drawer. The cup was replaced by a copy of the original, made by Howard Vaughton, the former Aston Villa player and England international, who had opened
a silversmith's business after his retirement from the game.
</item 8>

<item 9>
FA Cup
The final has never been contested by two teams from outside the top division and there have only been eight winners who weren't in the top flight: Notts County
(1894); Tottenham Hotspur (1901); Wolverhampton Wanderers (1908); Barnsley (1912); West Bromwich Albion (1931); Sunderland (1973), Southampton (1976) and West
Ham United (1980). With the exception of Tottenham, these clubs were all playing in the second tier (the old Second Division) - Tottenham were playing in the
Southern League and were only elected to the Football League in 1908, meaning they are the only non-league winners of the FA Cup. Other than Tottenham's
victory, only 24 finalists have come from outside English football's top tier, with a record of 7 wins and 17 runners-up: and none at all from the third tier or
lower, Southampton (1902) being the last finalist from outside the top two tiers.
</item 9>

<item 10>
Everton F.C.
Formed in 1878, Everton were founding members of The Football League in 1888 and won their first league championship two seasons later. Following four league
titles and two FA Cup wins, Everton experienced a lull in the immediate post World War Two period until a revival in the 1960s which saw the club win two league
championships and an FA Cup. The mid-1980s represented their most recent period of sustained success, with two League Championship successes, an FA Cup, and the
1985 European Cup Winners' Cup. The club's most recent major trophy was the 1995 FA Cup. The club's supporters are known as Evertonians.
</item 10>
=== END ITEM id=931e0c4a0425d797 ===

=== ITEM id=8e0811ef5ab80103 ===
Gold sentences and facts:
Sentence 0: The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare. The first year (1914) it went mainstream, the Socialist party had 27 more registered members than the Prohibition Party, who were some members of the Suffrage movement. The Socialist party was similar to the Progressive Party in the county, as it tried from the outskirts of government to make change. While Socialism failed its first year, it still received attention from the press who was aware of the October Revolution (1918) in Russia (Now the Soviet Union) by a similarly named government led by Vladimir Lenin.
  Fact 0.0: The Socialist Party of Oregon in Columbia County, Oregon began around the First Red Scare.
  Fact 0.1: In the first year (1914) the Socialist Party went mainstream.
  Fact 0.2: In 1914 the Socialist Party had 27 more registered members than the Prohibition Party.
  Fact 0.3: The Prohibition Party members were some members of the Suffrage movement.
  Fact 0.4: The Socialist Party was similar to the Progressive Party in the county, as both tried from the outskirts of government to make change.
  Fact 0.5: Socialism failed in its first year.
  Fact 0.6: Socialism still received attention from the press.
  Fact 0.7: The press was aware of the October Revolution (1918) in Russia (now the Soviet Union).
  Fact 0.8: The October Revolution was led by a similarly named government led by Vladimir Lenin.
Sentence 1: Though much of downtown Portland is relatively flat, the foothills of the Tualatin Mountains, more commonly referred to locally as the ``West Hills '', pierce through the northwest and southwest reaches of the city. Council Crest Park, commonly thought of as the highest point within city limits, is in the West Hills and rises to an elevation of 1,073 feet (327 m) The city's actual high point is a little - known and infrequently accessed point (1,180 feet) near Forest Park. The highest point east of the river is Mt. Tabor, an extinct volcanic cinder cone, which rises to 636 feet (194 m). Nearby Powell Butte and Rocky Butte rise to 614 feet (187 m) and 612 feet (187 m), respectively. To the west of the Tualatin Mountains lies the Oregon Coast Range, and to the east lies the actively volcanic Cascade Range. On clear days, Mt. Hood and Mt. St. Helens dominate the horizon, while Mt. Adams and Mt. Rainier can also be seen in the distance.
  Fact 1.0: Much of downtown Portland is relatively flat.
  Fact 1.1: The foothills of the Tualatin Mountains, locally called the 'West Hills', pierce through the northwest and southwest reaches of the city.
  Fact 1.2: Council Crest Park is commonly thought of as the highest point within city limits.
  Fact 1.3: Council Crest Park is in the West Hills.
  Fact 1.4: Council Crest Park rises to an elevation of 1,073 feet (327 m).
  Fact 1.5: The city's actual high point is a little-known and infrequently accessed point at 1,180 feet near Forest Park.
  Fact 1.6: The highest point east of the river is Mt. Tabor.
  Fact 1.7: Mt. Tabor is an extinct volcanic cinder cone.
  Fact 1.8: Mt. Tabor rises to 636 feet (194 m).
  Fact 1.9: Powell Butte rises to 614 feet (187 m).
  Fact 1.10: Rocky Butte rises to 612 feet (187 m).
  Fact 1.11: To the west of the Tualatin Mountains lies the Oregon Coast Range.
  Fact 1.12: To the east lies the actively volcanic Cascade Range.
  Fact 1.13: On clear days, Mt. Hood and Mt. St. Helens dominate the horizon.
  Fact 1.14: On clear days, Mt. Adams and Mt. Rainier can also be seen in the distance.
Sentence 2: Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township. The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of the watershed are impaired due to siltation. The stream has several unnamed tributaries.
  Fact 2.0: Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States.
  Fact 2.1: Frozen Run is approximately long.
  Fact 2.2: Frozen Run flows through Hemlock Township.
  Fact 2.3: The watershed of Frozen Run has an area of an unstated size.
  Fact 2.4: Frozen Run flows through Frosty Valley.
  Fact 2.5: Frozen Run is near a fault.
  Fact 2.6: Frozen Run is designated as a coldwater fishery.
  Fact 2.7: Parts of the Frozen Run watershed are impaired due to siltation.
  Fact 2.8: Frozen Run has several unnamed tributaries.

Retrieved items:
<item 1>
Maine
Density 43.0 / sq mi (16.6 / km) Ranked 38th Median household income $50,756 (40th) Elevation Highest point Mount Katahdin 5,270 ft (1606.4 m) Mean 600 ft (180
m) Lowest point Atlantic Ocean Sea level Before statehood District of Maine (Massachusetts) Admission to Union March 15, 1820 (23rd) Governor Paul LePage (R)
President of the Senate Michael Thibodeau (R) Legislature Maine Legislature Upper house Senate Lower house House of Representatives U.S. Senators Susan Collins
(R) Angus King (I) U.S. House delegation Chellie Pingree (D) Bruce Poliquin (R) (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - ME Abbreviations ME, Me.
Website www.maine.gov
</item 1>

<item 2>
Devil Hole Run
Devil Hole Run (also known as Devil's Hole Run) is a tributary of Little Fishing Creek in Columbia County, Pennsylvania, in the United States. It is
approximately long and flows through Pine Township. The stream is mostly surrounded by forested land and it is part of a Locally Significant Area listed on the
Columbia County Natural Areas Inventory. It has a single named tributary. Plantlife common in the vicinity of the stream include hemlock trees. Trout inhabit
the stream itself.
</item 2>

<item 3>
Lake County, Oregon
Lake County is in the high desert region known as the Oregon Outback, on the northwestern edge of the Great Basin. The county is generally divided between the
communities around Lakeview and Paisley to the south and the communities around Christmas Valley, Fort Rock, and Silver Lake to the north.
</item 3>

<item 4>
Beddington Lake
Beddington Lake is a lake in Washington County, Maine, United States. It is located less than east of the Hancock County border, near the town of Beddington and
the intersection of Maine State Routes 9 and 193. The outflow and primary inflow to Beddington Lake is from the Narraguagus River. There are a number of unpaved
roads and private residences surrounding the lake.
</item 4>

<item 5>
Frozen Run
Frozen Run is a tributary of Hemlock Creek in Columbia County, Pennsylvania, in the United States. It is approximately long and flows through Hemlock Township.
The watershed of the stream has an area of . The stream flows through Frosty Valley and is also near a fault. It is designated as a coldwater fishery. Parts of
the watershed are impaired due to siltation. The stream has several unnamed tributaries.
</item 5>

<item 6>
Portland, Oregon
Though much of downtown Portland is relatively flat, the foothills of the Tualatin Mountains, more commonly referred to locally as the ``West Hills '', pierce
through the northwest and southwest reaches of the city. Council Crest Park, commonly thought of as the highest point within city limits, is in the West Hills
and rises to an elevation of 1,073 feet (327 m) The city's actual high point is a little - known and infrequently accessed point (1,180 feet) near Forest Park.
The highest point east of the river is Mt. Tabor, an extinct volcanic cinder cone, which rises to 636 feet (194 m). Nearby Powell Butte and Rocky Butte rise to
614 feet (187 m) and 612 feet (187 m), respectively. To the west of the Tualatin Mountains lies the Oregon Coast Range, and to the east lies the actively
volcanic Cascade Range. On clear days, Mt. Hood and Mt. St. Helens dominate the horizon, while Mt. Adams and Mt. Rainier can also be seen in the distance.
</item 6>

<item 7>
East Lake (Oregon)
East Lake is one of the twin lakes that occupy part of the Newberry Crater or caldera in Central Oregon, United States. It is located in the Deschutes National
Forest near the city of La Pine. The caldera was formed over 500,000 years ago from volcanic eruptions. East Lake's water comes from snow melt, rain fall, and
hot springs only. The average depth is , at the deepest point, and covers . East Lake is about higher in elevation and is to the east of its twin, Paulina Lake.
</item 7>

<item 8>
Maine
State of Maine État de Maine (French) Flag Seal Nickname (s): ``The Pine Tree State ''`` Vacationland'' Motto (s): ``Dirigo ''(Latin for`` I lead'', ``I guide
'', or`` I direct'') State song (s): ``State of Maine Song ''Official language None Spoken languages English: 92% French: 5% Other: ≤ 3% Demonym Mainer Capital
Augusta Largest city Portland Largest metro Greater Portland Area Ranked 39th Total 35,385 sq mi (91,646 km) Width 210 miles (338 km) Length 320 miles (515 km)%
water 13.5 Latitude 42 ° 58 ′ N to 47 ° 28 ′ N Longitude 66 ° 57 ′ W to 71 ° 5 ′ W Population Ranked 42nd Total 1,335,907 (2017 est.)
</item 8>

<item 9>
Mount View High School (Maine)
Mount View High School is a public high school located in Thorndike, Maine, United States. The school is a part of Maine School Administrative District 3, and
serves students from the towns of Brooks, Freedom, Jackson, Knox, Liberty, Monroe, Montville, Thorndike, Troy, Unity and Waldo.
</item 9>

<item 10>
Knob Mountain (Pennsylvania)
Knob Mountain (also known as Nob Mountain) is a ridge in the northeastern part of Columbia County, Pennsylvania and parts of Luzerne County, Pennsylvania. Its
elevation is over 1720 feet above sea level. Knob Mountain can be seen from a considerable distance, and is also visible from Bloomsburg. The peak of the
mountain is one of the highest points in Columbia County.
</item 10>
=== END ITEM id=8e0811ef5ab80103 ===

=== ITEM id=20d5103ace1c3d3e ===
Gold sentences and facts:
Sentence 0: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 0.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 0.1: The dynasty defeated Siam in 1614.
  Fact 0.2: The dynasty restored a smaller, more manageable kingdom.
  Fact 0.3: The restored kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 0.4: The Restored Toungoo kings created a legal and political framework.
  Fact 0.5: The basic features of the Restored Toungoo kings' legal and political framework would continue well into the 19th century.
  Fact 0.6: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 0.7: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 0.8: The dynasty's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 0.9: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 0.10: From the 1720s onward, the kingdom faced a nagging rebellion in Lan Na.
  Fact 0.11: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 0.12: Hanthawaddy forces sacked Ava in 1752.
  Fact 0.13: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 1: The Nahe mine is a large potash mine located in southern Laos in Khammouane Province. Nahe represents one of the largest potash reserves in Laos having estimated reserves of 226 million tonnes of ore grading 17.5% potassium chloride.
  Fact 1.0: The Nahe mine is a large potash mine.
  Fact 1.1: The Nahe mine is located in southern Laos in Khammouane Province.
  Fact 1.2: Nahe represents one of the largest potash reserves in Laos.
  Fact 1.3: Nahe has estimated reserves of 226 million tonnes of ore.
  Fact 1.4: The ore grades 17.5% potassium chloride.
Sentence 2: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 2.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 2.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 2.2: The Portuguese discovery of the Cape of Good Hope initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean.
  Fact 2.3: The Ottoman-Portuguese naval wars in the Indian Ocean took place throughout the 16th century.
  Fact 2.4: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 2.5: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean.
  Fact 2.6: The Ajuran Empire defied the Portuguese monopoly by employing a new coinage.
  Fact 2.7: The new coinage followed the Ottoman pattern.
  Fact 2.8: The new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 3: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 3.0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia.
  Fact 3.1: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 3.2: Myanmar lies along the Indian and Eurasian Plates.
  Fact 3.3: Myanmar lies to the southeast of the Himalayas.
  Fact 3.4: The Bay of Bengal is to the west of Myanmar.
  Fact 3.5: The Andaman Sea is to the south of Myanmar.
  Fact 3.6: Myanmar is strategically located near major Indian Ocean shipping lanes.

Retrieved items:
<item 1>
Somalis
Somalis (Somali: Soomaali, Arabic: صومال‎) are an ethnic group inhabiting the Horn of Africa (Somali Peninsula). The overwhelming majority of Somalis speak the
Somali language, which is part of the Cushitic branch of the Afro-Asiatic family. They are predominantly Sunni Muslim. Ethnic Somalis number around 16-20
million and are principally concentrated in Somalia (around 12.3 million), Ethiopia (4.6 million), Kenya (2.4 million), and Djibouti (464,600), with many also
residing in parts of the Middle East, North America and Europe.
</item 1>

<item 2>
Somalis
The Somali flag is an ethnic flag conceived to represent ethnic Somalis. It was created in 1954 by the Somali scholar Mohammed Awale Liban, after he had been
selected by the labour trade union of the Trust Territory of Somalia to come up with a design. Upon independence in 1960, the flag was adopted as the national
flag of the nascent Somali Republic. The five-pointed Star of Unity in the flag's center represents the Somali ethnic group inhabiting the five territories in
Greater Somalia.
</item 2>

<item 3>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 3>

<item 4>
Somalis
The history of Islam in Somalia is as old as the religion itself. The early persecuted Muslims fled to various places in the region, including the city of Zeila
in modern-day northern Somalia, so as to seek protection from the Quraysh. Somalis were among the first populations on the continent to embrace Islam. With very
few exceptions, Somalis are entirely Muslims, the majority belonging to the Sunni branch of Islam and the Shafi`i school of Islamic jurisprudence, although a
few are also adherents of the Shia Muslim denomination.
</item 4>

<item 5>
Somalis
While the distribution of Somalis per country in Europe is hard to measure because the Somali community on the continent has grown so quickly in recent years,
an official 2010 estimate reported 108,000 Somalis living in the United Kingdom. Somalis in Britain are largely concentrated in the cities of London, Sheffield,
Bristol, Birmingham, Cardiff, Liverpool, Manchester, Leeds, and Leicester, with London alone accounting for roughly 78% of Britain's Somali population. There
are also significant Somali communities in Sweden: 57,906 (2014); the Netherlands: 37,432 (2014); Norway: 38,413 (2015); Denmark: 18,645 (2014); and Finland:
16,721 (2014).
</item 5>

<item 6>
Djibouti
Djibouti ( (listen) jih-BOO-tee; Afar: Yibuuti, Arabic: جيبوتي‎ Jībūtī, French: Djibouti, Somali: Jabuuti, officially the Republic of Djibouti) is a country
located in the Horn of Africa. It is bordered by Eritrea in the north, Ethiopia in the west and south, and Somalia in the southeast. The remainder of the border
is formed by the Red Sea and the Gulf of Aden at the east. Djibouti occupies a total area of 23,200 km2 (8,958 sq mi). The state of Djibouti is predominantly
inhabited by two ethnic groups, the Somali and the Afar people, the Somalis being the major ethnic group of the country.
</item 6>

<item 7>
Somalis
A referendum was held in neighboring Djibouti (then known as French Somaliland) in 1958, on the eve of Somalia's independence in 1960, to decide whether or not
to join the Somali Republic or to remain with France. The referendum turned out in favour of a continued association with France, largely due to a combined yes
vote by the sizable Afar ethnic group and resident Europeans. There was also widespread vote rigging, with the French expelling thousands of Somalis before the
referendum reached the polls. The majority of those who voted no were Somalis who were strongly in favour of joining a united Somalia, as had been proposed by
Mahmoud Harbi, Vice President of the Government Council. Harbi was killed in a plane crash two years later. Djibouti finally gained its independence from France
in 1977, and Hassan Gouled Aptidon, a Somali who had campaigned for a yes vote in the referendum of 1958, eventually wound up as Djibouti's first president
(1977–1991).
</item 7>

<item 8>
Somalis
Following World War II, Britain retained control of both British Somaliland and Italian Somaliland as protectorates. In 1945, during the Potsdam Conference, the
United Nations granted Italy trusteeship of Italian Somaliland, but only under close supervision and on the condition — first proposed by the Somali Youth
League (SYL) and other nascent Somali political organizations, such as Hizbia Digil Mirifle Somali (HDMS) and the Somali National League (SNL) — that Somalia
achieve independence within ten years. British Somaliland remained a protectorate of Britain until 1960.
</item 8>

<item 9>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 9>

<item 10>
Ogaden War
As Somalia gained military strength, Ethiopia grew weaker. In September 1974, Emperor Haile Selassie had been overthrown by the Derg (the military council),
marking a period of turmoil. The Derg quickly fell into internal conflict to determine who would have primacy. Meanwhile, various anti-Derg as well as
separatist movements began throughout the country. The regional balance of power now favoured Somalia.
</item 10>
=== END ITEM id=20d5103ace1c3d3e ===
