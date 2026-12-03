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

=== ITEM id=451b6f0dfc5f4997 ===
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
Tinson Pen Aerodrome
Tinson Pen Aerodrome in Kingston, Jamaica is the largest of Jamaica's three domestic airports. It is located on Marcus Garvey Drive, a major highway that links
Kingston to the nearby residential community of Portmore. The airport is also located near the Kingston Free Zone, a transshipment port. The airport caters
mainly to business travellers. The airport also provides a vital commercial link between the cities of Kingston and Montego Bay.
</item 1>

<item 2>
Alamnagar
Alamnagar (community development block) is one of the administrative divisions of Madhepura district in the Indian state of Bihar. The block headquarters are
located at a distance of 58 km from the district headquarters, namely, Madhepura. The name of Alamnagar is named for Shah Alamgir.
</item 2>

<item 3>
Dell
Dell assembled computers for the EMEA market at the Limerick facility in the Republic of Ireland, and once employed about 4,500 people in that country. Dell
began manufacturing in Limerick in 1991 and went on to become Ireland's largest exporter of goods and its second-largest company and foreign investor. On
January 8, 2009, Dell announced that it would move all Dell manufacturing in Limerick to Dell's new plant in the Polish city of Łódź by January 2010. European
Union officials said they would investigate a €52.7million aid package the Polish government used to attract Dell away from Ireland. European Manufacturing
Facility 1 (EMF1, opened in 1990) and EMF3 form part of the Raheen Industrial Estate near Limerick. EMF2 (previously a Wang facility, later occupied by
Flextronics, situated in Castletroy) closed in 2002,[citation needed] and Dell Inc. has consolidated production into EMF3 (EMF1 now[when?] contains only
offices). Subsidies from the Polish government did keep Dell for a long time.
</item 3>

<item 4>
Yala National Park
Yala (යාල) National Park is the most visited and second largest national park in Sri Lanka, bordering the Indian Ocean. The park consists of five blocks, two of
which are now open to the public, and also adjoining parks. The blocks have individual names such as, Ruhuna National Park (Block 1), and Kumana National Park
or 'Yala East' for the adjoining area. It is situated in the southeast region of the country, and lies in Southern Province and Uva Province. The park covers
979 square kilometres (378 sq mi) and is located about 300 kilometres (190 mi) from Colombo. Yala was designated as a wildlife sanctuary in 1900, and, along
with Wilpattu was one of the first two national parks in Sri Lanka, having been designated in 1938. The park is best known for its variety of wild animals. It
is important for the conservation of Sri Lankan elephants, Sri Lankan leopards and aquatic birds.
</item 4>

<item 5>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Manchester, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 5>

<item 6>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 6>

<item 7>
Richmond, Virginia
The Greater Richmond area was named the third-best city for business by MarketWatch in September 2007, ranking behind only the Minneapolis and Denver areas and
just above Boston. The area is home to six Fortune 500 companies: electric utility Dominion Resources; CarMax; Owens & Minor; Genworth Financial; MeadWestvaco;
McKesson Medical-Surgical and Altria Group. However, only Dominion Resources and MeadWestvaco are headquartered within the city of Richmond; the others are
located in the neighboring counties of Henrico and Hanover. In 2008, Altria moved its corporate HQ from New York City to Henrico County, adding another Fortune
500 corporation to Richmond's list. In February 2006, MeadWestvaco announced that they would move from Stamford, Connecticut, to Richmond in 2008 with the help
of the Greater Richmond Partnership, a regional economic development organization that also helped locate Aditya Birla Minacs, Amazon.com, and Honeywell
International, to the region.
</item 7>

<item 8>
Lime Kiln Valley AVA
The Lime Kiln Valley AVA is an American Viticultural Area located in the larger Cienega Valley AVA in San Benito County, California. This appellation spans and
was granted AVA status in 1982. The soil in the region is composed of foundations of limestone and dolomite with sandy, gravelly loam above. The area has a wide
diurnal temperature variation of up to , with daytime temperatures in to range during the summer growing seasons. The AVA is home to old vine Mourvedre
plantings.
</item 8>

<item 9>
Hyderabad
Although the city is not particularly noted for theatre and drama, the state government promotes theatre with multiple programmes and festivals in such venues
as the Ravindra Bharati, Shilpakala Vedika and Lalithakala Thoranam. Although not a purely music oriented event, Numaish, a popular annual exhibition of local
and national consumer products, does feature some musical performances. The city is home to the Telugu film industry, popularly known as Tollywood and as of
2012[update], produces the second largest number of films in India behind Bollywood. Films in the local Hyderabadi dialect are also produced and have been
gaining popularity since 2005. The city has also hosted international film festivals such as the International Children's Film Festival and the Hyderabad
International Film Festival. In 2005, Guinness World Records declared Ramoji Film City to be the world's largest film studio.
</item 9>

<item 10>
Kuthenkully
Kuthenkully or Kuthenkuli is a village in Tamil Nadu, India. It is in the Radhapuram taluk of Tirunelveli district. It gets its name from "kuthen" which means
the Hindu god Shiva who does "kazhi nadanam" or cosmic dance.
</item 10>

<item 11>
CKVI-FM
CKVI-FM is a Canadian community radio station, owned and operated by Kingston Collegiate and Vocational Institute in Kingston, Ontario. The station broadcasts
at 91.9 on the FM dial, and uses the on-air brand "The Cave". CKVI was the first high school radio station to be granted a broadcasting license by the CRTC.
</item 11>

<item 12>
Koothanur
Koothanur is a town situated in the Tiruvarur district of Tamil Nadu, India. The town is located at a distance of 25 kilometres from Tiruvarur. A temple for
Saraswati, the Hindu goddess of learning is situated in this place. Koothanur is the only temple in Tamil Nadu for the goddess Saraswati. Saraswati is
considered as the goddess of knowledge so people believe that if they worship this deity they will become good in knowledge.
</item 12>

<item 13>
List of Ramon Magsaysay Award winners
Year Recipient Nationality or Base Country Pandurang Shastri Athavale India 2001 Oung Chanthol Cambodia 2001 Dita Indah Sari Indonesia 2002 Sandeep Pandey India
2003 Aniceto Guterres Lopes Timor - Leste Benjamin Abadiano Philippines 2005 Hye - Ran Yoon South Korea 2006 Arvind Kejriwal India 2007 Chen Guangcheng China
2007 Chung To United States in Hong Kong 2008 Ananda Galappatti Sri Lanka 2009 Ka Hsaw Wa Burma 2011 Nileema Mishra India 2012 Ambrosius Ruwindrijarto Indonesia
2014 Randy Halasan Philippines 2015 Sanjiv Chaturvedi India 2016 Thodur Madabusi Krishna India
</item 13>

<item 14>
Villas, Florida
Villas is a census designated place (CDP) in Lee County, Florida, United States. The population was 11,346 at the 2000 census. It is part of the Cape Coral-Fort
Myers, Florida Metropolitan Statistical Area.
</item 14>

<item 15>
Kingfisher plc
Kingfisher plc is a British multinational retailing company headquartered in London, with regional offices located across the United Kingdom and Republic of
Ireland. It is the largest home improvement retailer in Europe, and the third largest in the world (behind The Home Depot and Lowe's).
</item 15>

<item 16>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 16>

<item 17>
Laisvės alėja
Laisvės Alėja (literally Liberty Boulevard or Liberty Avenue) is a prominent pedestrian street in the city of Kaunas, Lithuania. It stretches between the
St. Michael the Archangel's Byzantine-style church to the Central Post Office and Tadas Ivanauskas Zoological Museum, around the Kaunas Old Town, the oldest
section of Kaunas. For a long time it was the main commercial district of Kaunas.
</item 17>

<item 18>
Richmond, Virginia
The Richmond Times-Dispatch, the local daily newspaper in Richmond with a Sunday circulation of 120,000, is owned by BH Media, a subsidiary of Warren Buffett's
Berkshire Hathaway company. Style Weekly is a standard weekly publication covering popular culture, arts, and entertainment, owned by Landmark Communications.
RVA Magazine is the city's only independent art music and culture publication, was once monthly, but is now issued quarterly. The Richmond Free Press and the
Voice cover the news from an African-American perspective.
</item 18>

<item 19>
Vijay Eswaran
Vijay Eswaran (born 7 October 1960) is a Malaysian businessman who is the Executive Chairman of the QI Group of Companies, which is headquartered in Hong Kong.
</item 19>

<item 20>
Manoj Bhargava
Manoj Bhargava is an Indian American businessman and philanthropist. He is the founder and CEO of Innovations Ventures LLC (dba Living Essentials LLC), the
company known for producing the 5 - hour Energy drink. By 2012 the brand had grown to do an estimated $1 billion in sales. In 2015, Bhargava pledged 99% of his
net worth to improving the well - being of the world's less fortunate.
</item 20>

<item 21>
Richmond, Virginia
Other Fortune 500 companies, while not headquartered in the area, do have a major presence. These include SunTrust Bank (based in Atlanta), Capital One
Financial Corporation (officially based in McLean, Virginia, but founded in Richmond with its operations center and most employees in the Richmond area), and
the medical and pharmaceutical giant McKesson (based in San Francisco). Capital One and Altria company's Philip Morris USA are two of the largest private
Richmond-area employers. DuPont maintains a production facility in South Richmond known as the Spruance Plant. UPS Freight, the less-than-truckload division of
UPS and formerly known as Overnite Transportation, has its corporate headquarters in Richmond.
</item 21>

<item 22>
Aklia
Aklia is a small village in the Mansa district of Punjab, India. The village is 24 kilometers from the cities of Mansa and Barnala. There are three gurdwaras
situated in the village, as well as a temple and a small mosque. There is an estimated population of 5000 people living in the residence/village of aklia. The
birth of the village is usually referenced to as a man whose name was Aklia, he fought to keep the village alive even after the villagers gave up hope.
</item 22>

<item 23>
Milio's Sandwiches
Milio's Sandwiches (formerly Big Mike's Super Subs) is a United States restaurant chain that mainly sells submarine sandwiches. The chain was founded in
Madison, Wisconsin by Mike Liautaud. in 1989. The company has 35 locations throughout Wisconsin, Minnesota, and Iowa The company headquarters are located in
Middleton, Wisconsin. Milio's was First Place in Madison Magazine's Best of Madison 2017 for Best Sandwich Spot and has been recognized for its community
involvement.
</item 23>

<item 24>
Hyderabad
The jurisdictions of the city's administrative agencies are, in ascending order of size: the Hyderabad Police area, Hyderabad district, the GHMC area
("Hyderabad city") and the area under the Hyderabad Metropolitan Development Authority (HMDA). The HMDA is an apolitical urban planning agency that covers the
GHMC and its suburbs, extending to 54 mandals in five districts encircling the city. It coordinates the development activities of GHMC and suburban
municipalities and manages the administration of bodies such as the Hyderabad Metropolitan Water Supply and Sewerage Board (HMWSSB).
</item 24>

<item 25>
Ashoka Chakra (military decoration)
List of award recipients, showing the year Year Recipient Refs. 2018 Jyoti Prakash Nirala # 2016 Hangpan Dada # 2015 Mohan Goswami # 2014 Mukund Varadarajan #
2014 Neeraj Kumar Singh # 2013 K. Prasad Babu # 2012 Navdeep Singh # 2011 Laishram Jyotin Singh # Rajesh Kumar # D. Sreeram Kumar 2009 Mohit Sharma # 2009
Bahadur Singh Bohra # 2009 Hemant Karkare # 2009 Vijay Salaskar # 2009 Ashok Kamte # 2009 Tukaram Omble # 2009 Gajender Singh Bisht # 2009 Sandeep Unnikrishnan
# 2009 Mohan Chand Sharma # 2009 Jojan Thomas # 2009 R.P. Diengdoh # 2009 Pramod Kumar Satapathy # 2008 Dinesh Raghu Raman # 2007 Radhakrishnan Nair Harshan #
2007 Chuni Lal # 2007
</item 25>

<item 26>
Bangladesh
Dhaka is Bangladesh's capital and largest city. There are 12 city corporations which hold mayoral elections: Dhaka South, Dhaka North, Chittagong, Comilla,
Khulna, Mymensingh, Sylhet, Rajshahi, Barisal, Rangpur, Gazipur and Narayanganj. Mayors are elected for five-year terms. Altogether there are 506 urban centres
in Bangladesh among which 43 cities have a population of more than 100000.
</item 26>

<item 27>
Bhotewodar
Bhotewodar,one of the main cities of Lamjung District. which is identified as the gateway of East Lamjung lies in the Gandaki zone, Nepal.It was named as
Bhotewodar as there was a cave (odhar) in this place where Bhotais used to take shelter during the winter time and used to sell their goods. So,it was named as
Bhotewodar later. It has three government schools and three private boarding schools. Bhakti Namuna Higher Secondary School was established in 2024 B.S.
Students can get education up to diploma level herein. It has got all kind of facilities like electricity, transportation, communication, health and so on. The
climate is very fine to settle. It lies near the Marsyangdi river. It has Middle Marsyangdi Hydropower House. Newars are the first inhabitants of this place.
Later on people from gurung community,Brahmin community chhetri community also have settled here. At the time of the 2001 Nepal census it had a population of
5897.
</item 27>

<item 28>
Pettai, Karaikal
Pettai is a panchayat village and revenue village in Pondicherry Union Territory, India. Administratively, Pettai is under the Thirunallar Taluk (formerly
Thirunallar Commune Panchayat) of Karaikal District, Pondicherry Union Territory. Pettai is situated on the banks of the Arasalar River, to the west of Karaikal
town and south of Thirunallar.
</item 28>

<item 29>
Miller Brewing Company
The Miller Brewing Company is an American beer brewing company headquartered in Milwaukee, Wisconsin. The company has brewing facilities in Albany, Georgia;
Chippewa Falls, Wisconsin; Fort Worth, Texas; Irwindale, California; Milwaukee, Wisconsin; and Trenton, Ohio. On July 1, 2008, SABMiller formed MillerCoors, a
joint venture with rival Molson Coors to consolidate the production and distribution of its products in the United States, with each parent company's corporate
operations and international operations to remain separate and independent of the joint venture.
</item 29>

<item 30>
City Municipality of Velenje
The City Municipality of Velenje (; ) is one of eleven city municipalities of Slovenia. It lies in eastern Slovenia and was established in 1994. Its centre is
the town of Velenje. The area traditionally belongs to the region of Styria and has been since 1995 included in Savinja Statistical Region.
</item 30>

<item 31>
Blue Chip Conference
The Blue Chip Conference is a high school athletic conference in southwestern Indiana, United States. The conference's members are small A or AA high schools
located in Daviess, Dubois, Gibson, Knox, and Martin counties. The BCC was founded in 1968, with Barr-Reeve, Bloomfield, Loogootee, North Daviess, North Knox,
South Knox, and Springs Valley. Barr-Reeve had to wait until 1969 to be released from the Patoka Valley Conference to play in the league, and Loogootee also had
to wait until 1970 to leave the Southwestern Indiana Conference. The conference grew to 11 schools in the mid-1970s, but for the most part has stabilized at
nine schools since then with the only exception being the 6 year period between the addition of Wood Memorial in 2000 and loss of Forest Park in 2006 where the
count was at 10.
</item 31>

<item 32>
Malaviya Regional Engineering College
Malaviya Regional Engineering College, Jaipur is one of thirteen premium engineering colleges in India that came up with five Indian Institute of Technology to
promote quality technical education in India. In 2002, it was renamed to Malaviya National Institute of Technology, Jaipur.
</item 32>

<item 33>
Kokkuthoduvai
Kokkuthoduvai or Kokkuththoduvai (pronounced Kokkuth-thodu-vai) is a Town in the Mullaitivu District, Sri Lanka. Some say it translates to
'a-place-where-you-can-touch-the-Egret'. It is located about 30 km South-east of the District capital Mullaitivu. It is a coastal town, located next to Kokkilai
lagoon.
</item 33>

<item 34>
Nila Kaalam
Nila Kaalam (Tamil) (2001) is a straight-to-TV Tamil film directed by Gandhi Krishna. The film was also released at film festivals and child artiste, Udayaraj
went on to win National Film Award for Best Child Artist.
</item 34>

<item 35>
Cork (city)
Cork City is at the heart of industry in the south of Ireland. Its main area of industry is pharmaceuticals, with Pfizer Inc. and Swiss company Novartis being
big employers in the region. The most famous product of the Cork pharmaceutical industry is Viagra. Cork is also the European headquarters of Apple Inc. where
over 3,000 staff are involved in manufacturing, R&D and customer support. Logitech and EMC Corporation are also important IT employers in the area. Three
hospitals are also among the top ten employers in the city (see table below).
</item 35>

<item 36>
Madina Lake
Madina Lake is an American alternative rock band formed in Chicago in 2005. Madina Lake released their debut album "From Them, Through Us, to You" through
Roadrunner Records on March 27, 2007. Madina Lake won Best International Newcomer at the Kerrang! Awards 2007. The group disbanded in September 2013 before
reuniting in February 2017.
</item 36>

<item 37>
Zilwaukee, Michigan
Zilwaukee is a city in Saginaw County in the U.S. state of Michigan. The 2010 Census places the population at 1,658. The city is adjacent to and was created
from Zilwaukee Township. It is the home of the Zilwaukee Bridge.
</item 37>

<item 38>
Bardoli Satyagraha
The Bardoli Satyagraha of 1928, in the state of Gujarat, India during the period of the British Raj, was a major episode of civil disobedience and revolt in the
Indian Independence Movement. The movement was eventually led by Vallabhbhai Patel, and its success gave rise to Patel becoming one of the main leaders of the
independence movement.
</item 38>

<item 39>
Kathmandu
Kathmandu is located in the northwestern part of the Kathmandu Valley to the north of the Bagmati River and covers an area of 50.67 km2 (19.56 sq mi). The
average elevation is 1,400 metres (4,600 ft) above sea level. The city is directly bounded by several other municipalities of the Kathmandu valley: south of the
Bagmati by Lalitpur Sub-Metropolitan City (Patan) with which it today forms one urban area surrounded by a ring road, to the southwest by Kirtipur Municipality
and to the east by Madyapur Thimi Municipality. To the north the urban area extends into several Village Development Committees. However, the urban
agglomeration extends well beyond the neighboring municipalities, e. g. to Bhaktapur and just about covers the entire Kathmandu valley.
</item 39>

<item 40>
New Delhi
New Delhi has one of India's largest bus transport systems. Buses are operated by the state-owned Delhi Transport Corporation (DTC), which owns largest fleet of
compressed natural gas (CNG)-fueled buses in the world. Personal vehicles especially cars also form a major chunk of vehicles plying on New Delhi roads. New
Delhi has the highest number of registered cars compared to any other metropolitan city in India. Taxis and Auto Rickshaws also ply on New Delhi roads in large
numbers. New Delhi has one of the highest road density in India.
</item 40>

<item 41>
Thirukkanur
Thirukkanur is a village in the union territory of Puducherry, India. It one of 16 villages located in Mannadipet commune panchayat of the Villianur taluk. It
is bordered by the state of Tamil Nadu both to the east and west.
</item 41>

<item 42>
KCC Corporation
KCC Corporation (renamed from Kumkang Korea Chemicals Co., Ltd. on February 25, 2005) is a Korean chemical and auto parts manufacturer, headquartered in Seoul,
South Korea.
</item 42>

<item 43>
Avani, Kolar
Avani is a small village in Mulabaagilu taluk, Kolara district in Karnataka, India, about ten miles from Kolar Gold Fields. The village is located at 32 km from
Kolara, the district centre and 13 km from Mulabaagilu, the Taluk headquarters. It is a popular location for rock climbing.
</item 43>

<item 44>
Lion (automobile)
The Lion was an automobile built in Adrian, Michigan, United States, by the Lion Motor Car Company from 1909-12. The Lion had a four-cylinder 40 hp engine, and
was available in at least three body types. The 1912 model cost $1,600 and came equipped with internal expanding brakes with drums of diameter. A fire in 1912
destroyed 150 cars in the factory, and the company never recovered and closed. Only two examples remain; one in a museum in Adrian, Michigan and another in
Australia.
</item 44>

<item 45>
Dimuthu Bandara Abayakoon
Dimuthu Bandara Abayakoon (born September 6, 1971) is a Sri Lankan politician, belonging to the Janatha Vimukthi Peramuna. In the 2004 election he was elected
as a representative of Kandy District in the Parliament of Sri Lanka, standing as a United People's Freedom Alliance candidate. He resides in Kandy.
</item 45>

<item 46>
Badureliya Sports Club
Badureliya Sports Club is a first-class cricket team in Sri Lanka. It plays its home matches at Surrey Village Cricket Ground, Maggona.
</item 46>

<item 47>
Melbourne
The city previously held the nation's premier long distance swimming event the annual Race to Prince's Bridge, in the Yarra River.
</item 47>

<item 48>
Madhusudan Mancha
Madhusudan Mancha is an auditorium in Dhakuria, Kolkata, West Bengal, India. It is named after Bengali poet Michael Madhusudan Dutt. This is controlled and
managed by the Information and Cultural Affairs Department, Government of West Bengal. This auditorium is regularly used for theatres. This auditorium is
inaugurated on 12 October 1995 by Jyoti Basu, Chief Minister of West Bengal at that time.
</item 48>

<item 49>
Middle Valley, Tennessee
Middle Valley is a census-designated place (CDP) in Hamilton County, Tennessee, United States. The population was 12,684 at the 2010 census. It is part of the
Chattanooga, TN–GA Metropolitan Statistical Area.
</item 49>

<item 50>
Kempegowda International Airport
Kempegowda International Airport (IATA: BLR, ICAO: VOBL) is an international airport serving Bangalore, the capital of the Indian state of Karnataka. Spread
over 4,000 acres (1,600 ha), it is located about 40 kilometres (25 mi) north of the city near the village of Devanahalli. It is owned and operated by Bangalore
International Airport Limited (BIAL), a public -- private consortium. The airport opened in May 2008 as an alternative to increased congestion at HAL Airport,
the original primary commercial airport serving the city. It is named after Kempe Gowda I, the founder of Bangalore. Kempegowda International Airport became
Karnataka's first fully solar powered airport developed by CleanMax Solar.
</item 50>

<item 51>
Vancouver Community Library
The Vancouver Community Library is a library in Vancouver, Washington, in the United States. Part of the Fort Vancouver Regional Library District, the
83,000-square-foot library is the second largest in the Portland metropolitan area, second to the Central Library in Portland, Oregon. The library's grand
opening was held on July 17, 2011. It is a LEED Gold Certified building.
</item 51>

<item 52>
News World India
News World India Launched August 2015 Owned by F7 Broadcast Pvt. Ltd. Picture format 4: 3 (576i, SDTV) Country India Language Hindi Broadcast area PAN India
Headquarters Film City, Noida, Uttar Pradesh Website (1) (2) (3) Availability Satellite Tata Sky Channel No. 525 Airtel Channel No. 324 Den Channel No. 312 (UP,
UK) Cable DigiCable Channel No. 225 (Mumbai, Maharashtra) InDigital Channel No 380 (Mum, MH) Den Channel No 326 (Mum, MH) JPR Digital Channel No. 185 (Mum, MH)
DIGI Space Channel No. 176 (Mum, MH) SSS Channel No. 172 (Mum, MH) Hathway Channel No. 226 (Mum, MH) Digicable Channel No. 205 (MP Bhopal) Digicable Channel No.
307 (Indore) Digicable Channel No. 225 (Jabalpur)
</item 52>

<item 53>
Thiruvalluvar College of Engineering and Technology
Thiruvalluvar College of Engineering and Technology or popularly known as TCET, located in Vandavasi, Tamil Nadu, India is a private educational institution in
India.
</item 53>

<item 54>
Sri Lanka Matha
There are differing accounts as to the origin of the Sri Lanka Matha. The most widely held view is that Sri Lankan composer Ananda Samarakoon wrote the music
and lyrics to the song inspired / influenced by Bengali poet Rabindranath Tagore. A minority suggest that Tagore wrote the anthem in full. Some have suggested
that Tagore wrote the music whilst Samarakoon wrote the lyrics. Samarakoon had been a pupil of Tagore at Visva - Bharati University, Santiniketan. After
returning to Ceylon Samarakoon taught music at Mahinda College, Galle. The song, which was then known as Namo Namo Mata, was first sung by students at Mahinda
College. After it was sung by the choir from Musaeus College, Colombo at a public event it became hugely popular in Ceylon and was widely played on radio.
</item 54>

<item 55>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 55>

<item 56>
Munyonyo
Munyonyo is an area on the northern shores of Lake Victoria and part of the metropolitan area of Kampala, in Makindye Division. Kampala is the capital and
largest city of Uganda.
</item 56>

<item 57>
Tamil Nadu State Election Commission
Tamil Nadu State Election Commission தமிழ்நாடு மாநில தேர்தல் ஆணையம் Agency overview Formed 15 July 1994 Jurisdiction Tamil Nadu Local Bodies Headquarters
Chennai Minister responsible Thiru S.P. Velumani, Minister for Municipal Administration, Rural Development, Panchayats and Panchayat Unions, Poverty Alleviation
Programmes, Rural Indebtedness, Urban and Rural Water Supply, Implementation of Special Programme Agency executives Mr. Malik Feroz Khan, I.A.S, (R), Tamil Nadu
State Election Commissioner T.S. Rajasekar, I.A.S.,, Secretary Website (1)
</item 57>

<item 58>
Vijay Award for Best Male Playback Singer
The Vijay for Best Male Playback Singer is given by STAR Vijay as part of its annual Vijay Awards ceremony for Tamil (Kollywood) films. The award was first
given in 2007.
</item 58>

<item 59>
Kipling GO Station
Kipling GO Station is a GO Transit railway station along the Milton line rail corridor in the Greater Toronto Area, Ontario, Canada. It is located at 27 St.
Albans Road in the Islington-City Centre West neighbourhood of Toronto (formerly Etobicoke), near Dundas Street. It is connected to the TTC's Kipling station on
the Bloor-Danforth subway line which is right underneath it.
</item 59>

<item 60>
Indian Premier League
Indian Premier League (IPL) Official IPL logo Countries India Administrator BCCI Format Twenty20 First tournament 2008 Last tournament 2017 Next tournament 2018
Tournament format Double round - robin league and Playoffs Number of teams 8 Current champion Mumbai Indians (3rd title) Most successful Mumbai Indians (3
titles) Most runs Suresh Raina (4658) Most wickets Lasith Malinga (154) TV List of broadcasters Website iplt20.com 2018 IPL season
</item 60>

<item 61>
Tolyatti
The construction of the Kuybyshev Dam and Hydroelectric Station on the Volga River in the 1950s created the Kuybyshev Reservoir, which covered the existing
location of the city, and it was completely rebuilt on a new site. In 1964, the city was renamed Tolyatti (after Palmiro Togliatti, the longest-serving
secretary of the Italian Communist Party).
</item 61>

<item 62>
Biltmore Records
Biltmore Records was a United States based record label active from 1949 through 1951. The label was headquartered in New York City. Biltmore Records were often
reissues of recordings no longer in the catalogues of other labels. When RCA Victor found out that Biltmore were making unauthorized reissues of material
originally recorded by Victor, they sued Biltmore, putting Biltmore out of business.
</item 62>

<item 63>
Yelasi
Yelasi is a small village in Sorab Taluk in Shimoga district of Karnataka state, India. It belongs to the Bangalore division. It is located 83 km towards the
west from district headquarters, Shimoga.
</item 63>

<item 64>
American Thermos Bottle Company Laurel Hill Plant
The American Thermos Bottle Company Laurel Hill Plant, located in the Laurel Hill section of Norwich, Connecticut, in the United States, includes 11
contributing buildings and two other contributing structures. The original plant was built during 1912–13 and used a historic Italianate house as a company
office building. The plant was the primary factory where Thermos brand vacuum flask bottles were manufactured from 1913 to 1984. The plant is historically
significant to its connection to the Thermos Company and the history of Norwich. The complex is architecturally significant because it displays the adaptive use
of industrial mill design to new industry. It was added to the National Register of Historic Places in 1989.
</item 64>

<item 65>
Kathmandu
Kathmandu(/ˌkɑːtmɑːnˈduː/; Nepali pronunciation: [kɑʈʰmɑɳɖu]) is the capital and largest municipality of Nepal. It also hosts the headquarters of the South
Asian Association for Regional Cooperation (SAARC). It is the only city of Nepal with the administrative status of Mahanagar (Metropolitan City), as compared to
Upa-Mahanagar (Sub-Metropolitan City) or Nagar (City). Kathmandu is the core of Nepal's largest urban agglomeration located in the Kathmandu Valley consisting
of Lalitpur, Kirtipur, Madhyapur Thimi, Bhaktapur and a number of smaller communities. Kathmandu is also known informally as "KTM" or the "tri-city". According
to the 2011 census, Kathmandu Metropolitan City has a population of 975,453 and measures 49.45 km2 (19.09 sq mi).
</item 65>

<item 66>
Vijayawada
Vijayawada is a city in the Andhra Pradesh Capital Region, on the banks of River Krishna in Krishna district of the Indian state of Andhra Pradesh. The city is
the third most densely populated in the urban population of built - up areas in the world. Vijayawada is classified as a Y - grade city as per the Sixth Central
Pay Commission. Vijayawada is the commercial headquarters of Andhra Pradesh. It was recognised as a ``Global City of the Future ''by McKinsey Quarterly, which
expected an increase to GDP of $17 billion by 2025.
</item 66>

<item 67>
Ranipet
Ranipet also known as Ranipettai (lit. Queen's colony) is a suburb town and industrial hub of Vellore city in the state of Tamil Nadu in southern India. It is a
medium-sized community located about 20 kilometers from the Vellore city center (from Vellore Fort) and also Ranipet is a part of vellore metropolitan area and
100 kilometers from Chennai, the fourth largest urban area in India. It is a major industrial town located on NH 4 Chennai-Bangalore highway.
</item 67>

<item 68>
Upper Mississippi River Valley AVA
The Upper Mississippi River Valley AVA is an American Viticultural Area covering 29,914 square miles (77,477 square kilometers, or 19,144,960 acres) located
along the Upper Mississippi River and its tributaries in northwest Illinois, northeast Iowa, southeast Minnesota and southwest Wisconsin. Certified by the
United States Department of the Treasury's Alcohol and Tobacco Tax and Trade Bureau on July 22, 2009, it is the largest AVA in the United States. The AVA
encompasses an area 50 times larger than the Bordeaux wine regions of France.
</item 68>

<item 69>
Linndale, Ohio
Linndale is the smallest village in Cuyahoga County, Ohio, United States. It is landlocked, surrounded by the cities of Cleveland and Brooklyn. According to the
2010 census, the village achieved the second highest growth rate in Cuyahoga County: 53% as the population increased from 117 to 179, although the last house
was built in 1968 and there are only 37 residential addresses.
</item 69>

<item 70>
Šiauliai
Šiauliai (; ) is the fourth largest city in Lithuania, with a population of 107,086. From 1994 to 2010 it was the capital of Šiauliai County.
</item 70>

<item 71>
Vilaiyaadu Mankatha
Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and
were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film
featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the
title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without
any variation.
</item 71>

<item 72>
Hyderabad
In 2013, the Bombay Stock Exchange (BSE) facility in Hyderabad was forecast to provide operations and transactions services to BSE-Mumbai by the end of 2014.
The growth of the financial services sector has helped Hyderabad evolve from a traditional manufacturing city to a cosmopolitan industrial service centre. Since
the 1990s, the growth of information technology (IT), IT-enabled services (ITES), insurance and financial institutions has expanded the service sector, and
these primary economic activities have boosted the ancillary sectors of trade and commerce, transport, storage, communication, real estate and retail.
</item 72>

<item 73>
Cochin International Airport
With over 2 million sq ft in area, the airport's Terminal 3 is India's fourth largest terminal. On 18 August 2015, Cochin International Airport became the
world's first fully solar powered airport with the inauguration of a dedicated solar plant.
</item 73>

<item 74>
Santa Monica, California
Santa Monica has a bike action plan and recently launched a Bicycle sharing system in November 2015. The city is traversed by the Marvin Braude Bike Trail.
Santa Monica has received the Bicycle Friendly Community Award (Bronze in 2009, Silver in 2013) by the League of American Bicyclists. Local bicycle advocacy
organizations include Santa Monica Spoke, a local chapter of the Los Angeles County Bicycle Coalition. Santa Monica is thought to be one of the leaders for
bicycle infrastructure and programming in Los Angeles County.[citation needed]
</item 74>

<item 75>
Central Bus Station Thiruvananthapuram
Central Bus Station (CBS), also called Thampanoor Bus Station, is a bus station in Thiruvananthapuram, Kerala, India. It is located opposite the Trivandrum
Central Railway station at Thampanoor.It has an area of 7.41 acres serving the buses traveling on all routes in Kerala and other inter-state destinations such
as Nagercoil, Kanyakumari, Chennai, Bangalore etc.It is also the headquarters of the Kerala State Road Transport Corporation (KSRTC).
</item 75>

<item 76>
Devara Naadalli
Devara Naadalli (, "In God's Own Country") is a 2016 Indian Kannada language political thriller film written and directed by B. Suresha, inspired by an article
that appeared on "The Times of India" in 1998, of an incident that occurred in a town in coastal Karnataka. It features an ensemble cast of Prakash Raj, Achyuth
Kumar, Mandya Ramesh and Sihi Kahi Chandru.
</item 76>

<item 77>
Sikyona
Sikyona () is a municipality in Corinthia, Greece. The seat of the municipality is in Kiato. Sikyona takes its name from the ancient city Sicyon, which was
located in the same territory.
</item 77>

<item 78>
Haringhata (community development block)
Haringhata is a community development block that forms an administrative division in Kalyani subdivision of Nadia district in the Indian state of West Bengal.
</item 78>

<item 79>
North Rajupalem
North Rajupalem is a major village in Kodavalur mandal, Nellore district, Andhra Pradesh, India. North Rajupalem (NRP) is developed industrially,
agriculturally. It is one of the major educational hubs in Kodavlur mandal. It is located 12 km from district headquarters Nellore.
</item 79>

<item 80>
Nassau Valley Vineyards
Nassau Valley Vineyards was the first winery in the state of Delaware in the United States, and is currently the largest in the state. When jazz singer Peggy
Raley decided to open a winery in Delaware, she first had to get the local state legislature to pass a law allowing wineries in the state. By 1991 she drafted
the necessary legislation, and she obtained a license and opened the vineyard in 1993. Until October 2007, when Pizzadili Winery opened, it was the first and
only winery in the state. There are eight acres of property at the site, and it caters to the beach-bound tourist traffic in the area.
</item 80>

<item 81>
Vanna Vanna Pookkal
Vanna Vanna Pookkal () is a 1992 Indian Tamil film, directed by Balu Mahendra, starring Prashanth, Mounika and Vinodhini. The film, produced by S. Thanu, had
musical score by Ilaiyaraaja. It won the National Film Award for Best Feature Film in Tamil at the 39th National Film Awards. The film completed a 100-day run
at the box-office. The film was dubbed in Telugu as "Prema Paatam".
</item 81>

<item 82>
Hyundai Aero City
The Hyundai Aero City (hangul:현대 에어로시티) is a heavy-duty single-decker bus built by Hyundai Motor Company and primarily used as a city bus and a intercity bus as
either a complete bus or a bus chassis. It is distinguishable by a front 'Aero City' badge, but the common Hyundai badge is usually on the rear. The model's
principal competitors is the Daewoo BS/BM bus series, but it also competed against the now-discontinued Kia AM bus series (originally Asia AM).
</item 82>

<item 83>
Dell
Dell previously had its headquarters in the Arboretum complex in northern Austin, Texas. In 1989 Dell occupied 127,000 square feet (11,800 m2) in the Arboretum
complex. In 1990, Dell had 1,200 employees in its headquarters. In 1993, Dell submitted a document to Round Rock officials, titled "Dell Computer Corporate
Headquarters, Round Rock, Texas, May 1993 Schematic Design." Despite the filing, during that year the company said that it was not going to move its
headquarters. In 1994, Dell announced that it was moving most of its employees out of the Arboretum, but that it was going to continue to occupy the top floor
of the Arboretum and that the company's official headquarters address would continue to be the Arboretum. The top floor continued to hold Dell's board room,
demonstration center, and visitor meeting room. Less than one month prior to August 29, 1994, Dell moved 1,100 customer support and telephone sales employees to
Round Rock. Dell's lease in the Arboretum had been scheduled to expire in 1994.
</item 83>

<item 84>
Bike, Ethiopia
Bike () is a town in central Ethiopia of the Somali Region in the Shinile Zone. It is located 72 km west of Shinile. The town is located on the main railway
between Djibouti City and Addis Ababa.
</item 84>

<item 85>
Hyderabad
Hyderabad's role in the pearl trade has given it the name "City of Pearls" and up until the 18th century, the city was also the only global trading centre for
large diamonds. Industrialisation began under the Nizams in the late 19th century, helped by railway expansion that connected the city with major ports. From
the 1950s to the 1970s, Indian enterprises, such as Bharat Heavy Electricals Limited (BHEL), Nuclear Fuel Complex (NFC), National Mineral Development
Corporation (NMDC), Bharat Electronics (BEL), Electronics Corporation of India Limited (ECIL), Defence Research and Development Organisation (DRDO), Hindustan
Aeronautics Limited (HAL), Centre for Cellular and Molecular Biology (CCMB), Centre for DNA Fingerprinting and Diagnostics (CDFD), State Bank of Hyderabad (SBH)
and Andhra Bank (AB) were established in the city. The city is home to Hyderabad Securities formerly known as Hyderabad Stock Exchange (HSE), and houses the
regional office of the Securities and Exchange Board of India (SEBI).
</item 85>

<item 86>
Vaughan Mills Terminal
Vaughan Mills Terminal is a transit terminal in York Region, Ontario, Canada, at 1 Bass Pro Mills Drive, near the northeast corridor of Vaughan Mills and the
intersection of Rutherford Road and Jane Street in Vaughan, Ontario. As of 2017, oneRide ticket machines are installed at this terminal.
</item 86>

<item 87>
Fatorda Stadium
In 2006, before the 2007–08 I-League, all four Goan clubs (Dempo S.C., Churchill Brothers S.C., Salgaocar S.C., and Sporting Clube de Goa) announced that The
Fatorda would be used as the home for all four teams' I-League matches. In 2014 Indian Super League club FC Goa announced it as their home ground.
</item 87>

<item 88>
Lake of Bays
Lake of Bays is a township within the District Municipality of Muskoka, Ontario, Canada. The township, situated north of Toronto, is named after the Lake of
Bays. During the 2016 census, the township had a population of 3,167 and encompassed of land.
</item 88>

<item 89>
Café Coffee Day
Coffee Day Global Limited Cafe Coffee Day logo Trading name Café Coffee Day Type Subsidiary of Coffee Day Enterprises Limited Traded as BSE: 539436 NSE:
COFFEEDAY (parent company) ISIN INE335K01011 Industry Coffeehouse Founded 1996; 22 years ago (1996) Headquarters Coffee Day Square, Vittal Mallya Road,
Bengaluru, Karnataka, India Number of locations 1,556 (17 October 2015) Area served India, Austria, Czech Republic, Malaysia and Egypt Key people V.G.
Siddhartha (Chairman) Products Coffee Tea Pastries cappuccino beverages Smoothies Revenue ₹13.26 billion (US $210 million) (2015) Number of employees 5000 +
Parent Coffee Day Enterprises Limited Subsidiaries Café Emporio Coffee Day Fresh 'n Ground Coffee Day Xpress Coffee Day Take Away Coffee Day Exports Coffee Day
Perfect Coffee Day Beverages Website www.cafecoffeeday.com
</item 89>

<item 90>
India Post
India Post A typical Indian Post office in Tamil Nadu Native name India Post भारतीय डाक Type Department under Ministry of Communications of Government of India
Industry Postal services, courier Founded 1 April 1854; 164 years ago (1854 - 04 - 01) Headquarters Dak Bhawan, Sansad Marg, New Delhi - 110001 Number of
locations 155,015 Key people Ananta Narayan Nanda, IPoS, Secretary, Department of Posts & Chairperson, Postal Services Board Director General, Postal Services
Services Letter post, parcel service, EMS, delivery, freight forwarding, third - party logistics, deposit account Revenue ₹129.39 billion (US $1.8 billion)
(2016) Net income ₹- 60.07 billion (US $− 840 million) (2016) Number of employees 448,840 (As of 31 March 2016) Website www.indiapost.gov.in
</item 90>

<item 91>
Cannondale Bicycle Corporation
The Cannondale Bicycle Corporation is an American division of Canadian conglomerate Dorel Industries that supplies bicycles. It is headquartered in Wilton,
Connecticut with manufacturing and assembly facilities in China.
</item 91>

<item 92>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 92>

<item 93>
Qingjian Group
In the Philippines, Qingjian has performed construction work funded by the Millennium Challenge Corporation, a US government foreign aid agency. It has won two
of four construction contract packages under the Millennium Challenge Corporation's road building program. As a joint venture with Mac Builders,it won contract
package 3 worth P2.46 to rehabilitate 64.58 kilometers of road from San Julian to Balangkayan in Eastern Samar and rehabilitate 17 bridges. Later on, Qingjian
was awarded in 2013, contract package 2 worth P2.5 billion for the rehabilitation of a 63.68-kilometer road in Eastern Samar.
</item 93>

<item 94>
Pune
Pune (Marathi pronunciation: (puɳe); English: / ˈpuːnə /;), formerly spelled Poona (1857 -- 1978), is the second largest city in the Indian state of
Maharashtra, after Mumbai. It is the ninth most populous city in the country with an estimated population of 3.13 million. Along with its industrial twin Pimpri
- Chinchwad as well as the three cantonment towns of Pune, Khadki and Dehu Road, Pune forms the urban core of the eponymous Pune Metropolitan Region (PMR).
According to the 2011 census, the urban area has a combined population of 5.05 million while the population of the metropolitan region is estimated at 7.27
million. Situated 560 metres (1,837 feet) above sea level on the Deccan plateau on the right bank of the Mutha river, Pune is also the administrative
headquarters of its namesake district. In the 18th century, the city was the seat of the Peshwas, the prime ministers of the Maratha Empire and so was one of
the most important political centres on the Indian subcontinent.
</item 94>

<item 95>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Farnham, Surrey, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 95>

<item 96>
Al Lith
Al Lith () is a city in the Tihamah region on the coast of the Red Sea south west of the holy city of Mecca. It is the fifth largest city in population in
Makkah Province, and it is one of the large sea ports of the Kingdom of Saudi Arabia on the Red Sea, and Miqat Yalamlam is located north of it. The estimated
population of Al Lith is over 72,000 people.
</item 96>

<item 97>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 97>

<item 98>
Kotamadya
Kotamadya is an obsolete term for governmental unit in Indonesia, equivalent to a town (chartered community). Now people use the term "kota" (city) to represent
the same governmental unit. However a "kota" in Indonesia isn't simply a city, it is independent of and the same level as Regency (Indonesia), to be
distinguished from other communities lie under the jurisdiction of a regency. A kotamadya is led by a walikotamadya. The term "madya" roughly means middle. The
word Kota is derived from Sanskrit/Pali word kota meaning 'fort'.
</item 98>

<item 99>
Dell
Dell was listed at number 51 in the Fortune 500 list, until 2014. After going private in 2013, the newly confidential nature of its financial information
prevents the company from being ranked by Fortune. In 2014 it was the third largest PC vendor in the world after Lenovo and HP. Dell is currently the #1 shipper
of PC monitors in the world. Dell is the sixth largest company in Texas by total revenue, according to Fortune magazine. It is the second largest non-oil
company in Texas – behind AT&T – and the largest company in the Greater Austin area. It was a publicly traded company (NASDAQ: DELL), as well as a component of
the NASDAQ-100 and S&P 500, until it was taken private in a leveraged buyout which closed on October 30, 2013.
</item 99>

<item 100>
LMV
LMV (Lidköping Mekaniska Verkstad) was a mechanical workshop in Lidköping, Sweden. They had plans for automobile production and in 1923 a prototype had been
made. The design was by Åke W Eklund. The car was impressive with its low weight (475 kg) and details well suited for the bad Swedish roads of the time. The car
was powered by a French four-cylinder CIMA engine with a Cozette carburettor. The car proved to be reliable, strong and with high acceleration. The plan was to
have various sub-contractors making the parts for the car and then having the parts assembled at the LMV plant. Via SKF Assar Gabrielsson, later founder of
Volvo, had many contacts with LMV, and it is possible that it was from LMV he got the idea to use several subcontractors.
</item 100>
=== END ITEM id=451b6f0dfc5f4997 ===
