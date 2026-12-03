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

=== ITEM id=e82e53b5672bdf1e ===
Gold sentences and facts:
Sentence 0: Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in 1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
  Fact 0.0: Sony Music Entertainment Inc. is sometimes known as Sony Music or SME.
  Fact 0.1: Sony Music Entertainment Inc. is an American music corporation.
  Fact 0.2: Sony Music Entertainment Inc. is managed and operated by Sony Corporation of America (SCA).
  Fact 0.3: Sony Corporation of America is a subsidiary of Japanese conglomerate Sony Corporation.
  Fact 0.4: In 1929, the enterprise was first founded as American Record Corporation (ARC).
  Fact 0.5: In 1938, ARC was renamed Columbia Recording Corporation.
  Fact 0.6: The 1938 renaming followed ARC's acquisition by CBS.
  Fact 0.7: In 1966, the company was reorganized to become CBS Records.
  Fact 0.8: In 1987, Sony Corporation of Japan bought the company.
  Fact 0.9: In 1991, Sony Corporation of Japan renamed the company SME.
  Fact 0.10: Sony Music Entertainment is the world's second largest recorded music company.
  Fact 0.11: Universal Music Group is the world's largest recorded music company.
Sentence 1: Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without any variation.
  Fact 1.0: Four songs were included as bonus tracks to the single release of 'Vilaiyaadu Mankatha'.
  Fact 1.1: All four bonus songs were part of earlier soundtracks by Yuvan Shankar Raja.
  Fact 1.2: All four bonus songs were marketed by Sony Music Entertainment.
  Fact 1.3: 'Dia Dia Dole' was performed by Suchitra for the film 'Avan Ivan'.
  Fact 1.4: 'Goa' is from the same-titled film and features vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy.
  Fact 1.5: 'Yogi Yogi Thaan' is from 'Yogi' and was sung by Blaaze and Neha Bhasin.
  Fact 1.6: The title track from 'Theeradha Vilaiyattu Pillai' was rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith.
  Fact 1.7: The four songs were added in their original composition without any variation.
Sentence 2: The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica, California.
  Fact 2.0: The Right Stuff Records is a reissue record label.
  Fact 2.1: The Right Stuff Records was part of EMI.
  Fact 2.2: EMI is now owned by Universal Music Group.
  Fact 2.3: The Right Stuff Records is based out of Santa Monica, California.
Sentence 3: Santa Monica was long inhabited by the Tongva people. Santa Monica was called Kecheek in the Tongva language. The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà, who camped near the present day intersection of Barrington and Ohio Avenues on August 3, 1769. There are two different versions of the naming of the city. One says that it was named in honor of the feast day of Saint Monica (mother of Saint Augustine), but her feast day is actually May 4. Another version says that it was named by Juan Crespí on account of a pair of springs, the Kuruvungna Springs (Serra Springs), that were reminiscent of the tears that Saint Monica shed over her son's early impiety.
  Fact 3.0: Santa Monica was long inhabited by the Tongva people.
  Fact 3.1: Santa Monica was called Kecheek in the Tongva language.
  Fact 3.2: The first non-indigenous group to set foot in the area was the party of explorer Gaspar de Portolà.
  Fact 3.3: Gaspar de Portolà's party camped near the present day intersection of Barrington and Ohio Avenues.
  Fact 3.4: Gaspar de Portolà's party camped there on August 3, 1769.
  Fact 3.5: There are two different versions of the naming of the city.
  Fact 3.6: One version says the city was named in honor of the feast day of Saint Monica (mother of Saint Augustine).
  Fact 3.7: The feast day of Saint Monica is actually May 4.
  Fact 3.8: Another version says Juan Crespí named the city on account of a pair of springs, the Kuruvungna Springs (Serra Springs).
  Fact 3.9: The Kuruvungna Springs were reminiscent of the tears that Saint Monica shed over her son's early impiety.

Retrieved items:
<item 1>
Voices of Wonder
Voices of Wonder aka Voice of Wonder Records was one of the most important rock record labels in Oslo, Norway in the early 1990s. The label was fronted by a
small and intimate record store on Olaf Ryes plass, which in addition to the labels own artists specialized in the English Earache Records and the American Sub
Pop labels.
</item 1>

<item 2>
Graeme Goodall
Graeme Goodall (1932 – 3 December 2014) was an Australian recording engineer and record label owner who was a key figure in the early days of Jamaica's
recording industry, constructing several of the Island's studios, co-founding Island Records, and operating other labels in the United Kingdom releasing
Jamaican music.
</item 2>

<item 3>
Jive Records
Jive Records was an American record label under the RCA Music Group formed in 1981 by Zomba Records. Formerly headquartered in New York City, the label was best
known for a string of successes with hip hop artists in the 1980s, and also in teen pop and boy bands during the 1990s and early 2000s.
</item 3>

<item 4>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first governor - general during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Monarch of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 4>

<item 5>
Pedro Álvares Cabral
His fleet of 13 ships sailed far into the western Atlantic Ocean, perhaps intentionally, where he made landfall on what he initially assumed to be a large
island. As the new land was within the Portuguese sphere according to the Treaty of Tordesillas, Cabral claimed it for the Portuguese Crown. He explored the
coast, realizing that the large land mass was probably a continent, and dispatched a ship to notify King Manuel I of the new territory. The continent was South
America, and the land he had claimed for Portugal later came to be known as Brazil. The fleet reprovisioned and then turned eastward to resume the journey to
India.
</item 5>

<item 6>
Scratchie Records
Initially, Scratchie was based in Chicago and had distribution through Mercury Records, but a year of legal wrangling ended the pact after Universal merged with
Mercury's parent company, Polygram. Scratchie then signed a deal with New Line and moved to New York City.
</item 6>

<item 7>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 7>

<item 8>
Francisco de Orellana
Francisco de Orellana (; 1511 – November 1546) was a Spanish explorer and conquistador. He completed the first known navigation of the entire length of the
Amazon River, which initially was named "Rio de Orellana." He also founded the city of Guayaquil in what is now Ecuador.
</item 8>

<item 9>
Nothing Records
Nothing Records was an American record label specializing in industrial rock and electronic music, founded by John Malm Jr. and Trent Reznor in 1992. It is
considered an example of a vanity label, where an artist is able to run a label with some degree of independence from within a larger parent company, in this
case being Interscope Records.
</item 9>

<item 10>
Calicut International Airport
Calicut International Airport , also known as Karipur Airport, is an international airport serving the cities of Kozhikode and Malappuram in Kerala, India. The
airport opened on 13 April 1988. It is located in Karipur, about from Kozhikode and from Malappuram. The airport serves as an operating base for Air India
Express. It was the twelfth-busiest airport in India in terms of overall passenger traffic. It is the third-busiest airport in Kerala after Kochi and
Thiruvananthapuram. It was given international airport status on 2 February 2006.
</item 10>

<item 11>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first Governor - General during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Emperor of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 11>

<item 12>
Vilaiyaadu Mankatha
Four songs were included as bonus tracks to the single release of "Vilaiyaadu Mankatha", all of which were part of earlier soundtracks by Yuvan Shankar Raja and
were marketed by Sony Music Entertainment. The four songs - "Dia Dia Dole" performed by Suchitra for the film "Avan Ivan", "Goa" from the same-titled film
featuring vocals by Krish, Ranjith, Tanvi Shah, Suchitra, Chynk Showtyme and Pav Bundy, "Yogi Yogi Thaan" from "Yogi" sung by Blaaze and Neha Bhasin and the
title track from "Theeradha Vilaiyattu Pillai" rendered by Andrea Jeremiah, Tanvi Shah, Vinaitha and Ranjith - were added in their original composition without
any variation.
</item 12>

<item 13>
Steve Loeb
Steve Loeb is an American composer, music producer and the owner of Greene Street Recording which Loeb opened in 1976 at 112 Greene Street in New York's Soho.
The forerunner of synthesizing the genres of heavy metal and hip-hop, Loeb produced chart records for 13 albums for heavy metal icons Riot and the Top 10 pop
single "Amityville" for rapper Lovebug Starski which Loeb wrote with rapper Kurtis Blow.
</item 13>

<item 14>
Sri Lanka Matha
There are differing accounts as to the origin of the Sri Lanka Matha. The most widely held view is that Sri Lankan composer Ananda Samarakoon wrote the music
and lyrics to the song inspired / influenced by Bengali poet Rabindranath Tagore. A minority suggest that Tagore wrote the anthem in full. Some have suggested
that Tagore wrote the music whilst Samarakoon wrote the lyrics. Tagore being directly involved in the creation of the song has been denied by some historians
like Indian Lipi Ghosh and Sri Lankan Sandagomi Coperahewa. Samarakoon had been a pupil of Tagore at Visva - Bharati University, Santiniketan. After returning
to Ceylon Samarakoon taught music at Mahinda College, Galle. The song, which was then known as Namo Namo Mata, was first sung by students at Mahinda College.
After it was sung by the choir from Musaeus College, Colombo at a public event it became hugely popular in Ceylon and was widely played on radio.
</item 14>

<item 15>
G. S. Gai
G. S. Gai (Govind Swamirao Gai) (3 March 1917 – 5 February 1995) was an Indian epigraphist, historical linguist, and historian, known for his expertise in
early-medieval Kannada language inscriptions. From 1962 until 1976, Gai was the Chief Epigraphist for the Archaeological Survey of India.
</item 15>

<item 16>
Love Around
"Love Around" was filmed entirely on location in Taiwan. Asia FM 92.7, the radio station depicted in the drama is an actual free to air radio station in Taiwan
with its headquarters and broadcasting station in Taoyuan City, Taoyuan County. The building and set used in the drama to depict the radio station is actually
an office building located at 257 Xinhu 2nd Rd., Neihu District, Taipei City, which is only a few blocks from Sanlih's broadcasting headquarters in the Neihu
District of Taipei. The resort that Zhou Zhen owns is the former "Leo Ocean Resort" now called "EHR Hotels & Resorts Yilan", located in Yilan County. The homes
of both main lead characters are located in the newly developed area of Danshui District New Taipei City.
</item 16>

<item 17>
Never Too Loud
Never Too Loud is the fourth studio album by Canadian hard rock band Danko Jones. It was recorded at Studio 606 in Los Angeles, with the Grammy Award winning
record producer Nick Raskulinecz.
</item 17>

<item 18>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 18>

<item 19>
Indian Premier League
Indian Premier League (IPL) Official IPL logo Countries India Administrator BCCI Format Twenty20 First tournament 2008 Last tournament 2017 Next tournament 2018
Tournament format Double round - robin league and Playoffs Number of teams 8 Current champion Mumbai Indians (3rd title) Most successful Mumbai Indians (3
titles) Most runs Suresh Raina (4658) Most wickets Lasith Malinga (154) TV List of broadcasters Website iplt20.com 2018 IPL season
</item 19>

<item 20>
Tittsworth
Jesse Tittsworth (born 26 February 1979), better known under his stage name Tittsworth, is an American DJ, producer, night club owner, and record label owner.
He has worked with the likes of Q-Tip, Theophilus London, Pitbull, Kid Sister and more. He has been featured on MTV, VIBE, Pitchfork, XLR8R, and countless other
outlets.
</item 20>

<item 21>
Proof of Life
The Republic of Tecala, where most of Proof of Life is set, is a fictional South American country. Tecala has long been the scene of an internal conflict
between its government forces and the Liberation Army of Tecala (ELT). The ELT was originally a Marxist guerrilla group supported by the Soviet Union, but after
the Soviet Union's dissolution in 1991, the ELT's primary source of funding fell through, and they began kidnapping people for ransom to fund their operations.
A map seen in the film is that of Ecuador. The country's capital Quito was chosen along with the eastern jungle and the nearby city of Baños de Agua Santa in
the Ecuadorian Andes.
</item 21>

<item 22>
Thirukkanur
Thirukkanur is a village in the union territory of Puducherry, India. It one of 16 villages located in Mannadipet commune panchayat of the Villianur taluk. It
is bordered by the state of Tamil Nadu both to the east and west.
</item 22>

<item 23>
Ranipet
Ranipet also known as Ranipettai (lit. Queen's colony) is a suburb town and industrial hub of Vellore city in the state of Tamil Nadu in southern India. It is a
medium-sized community located about 20 kilometers from the Vellore city center (from Vellore Fort) and also Ranipet is a part of vellore metropolitan area and
100 kilometers from Chennai, the fourth largest urban area in India. It is a major industrial town located on NH 4 Chennai-Bangalore highway.
</item 23>

<item 24>
Hyderabad
Hyderabad's role in the pearl trade has given it the name "City of Pearls" and up until the 18th century, the city was also the only global trading centre for
large diamonds. Industrialisation began under the Nizams in the late 19th century, helped by railway expansion that connected the city with major ports. From
the 1950s to the 1970s, Indian enterprises, such as Bharat Heavy Electricals Limited (BHEL), Nuclear Fuel Complex (NFC), National Mineral Development
Corporation (NMDC), Bharat Electronics (BEL), Electronics Corporation of India Limited (ECIL), Defence Research and Development Organisation (DRDO), Hindustan
Aeronautics Limited (HAL), Centre for Cellular and Molecular Biology (CCMB), Centre for DNA Fingerprinting and Diagnostics (CDFD), State Bank of Hyderabad (SBH)
and Andhra Bank (AB) were established in the city. The city is home to Hyderabad Securities formerly known as Hyderabad Stock Exchange (HSE), and houses the
regional office of the Securities and Exchange Board of India (SEBI).
</item 24>

<item 25>
CKVI-FM
CKVI-FM is a Canadian community radio station, owned and operated by Kingston Collegiate and Vocational Institute in Kingston, Ontario. The station broadcasts
at 91.9 on the FM dial, and uses the on-air brand "The Cave". CKVI was the first high school radio station to be granted a broadcasting license by the CRTC.
</item 25>

<item 26>
Casa Verona's Mosque
Casa Verona's Mosque is a mosque in the Muthialpet area of Georgetown in Chennai, India. It is one of the oldest mosques in the city and was constructed by Casa
Verona, a "dubash" of the British East India Company.
</item 26>

<item 27>
Necessary Records
Necessary Records is a record label based in the UK, founded by Warren Clarke, a former A&R executive at London Records and Edel, in 2003. Clarke describes that
the label was born out of a creative necessity. "It's an outlet for records that should and must be heard. An outlet for artists that deserve to and will, touch
the widest possible audience."
</item 27>

<item 28>
Unexploded
Unexploded is the name of a one-man rock band as well as the alias of its singer-songwriter member. Founded in 2002, Unexploded was asked to perform at several
festivals in 2004, but settled for releases on 2 compilations; one in Japan on Stargate Recordings Antenna Volume One in company with amongst others Bill
Laswell.
</item 28>

<item 29>
Elevating Entertainment Motion Pictures
Founded in 2007 by Grammy nominated, Dove Award winning artist, producer and filmmaker Dave Moody and his son Joshua Moody, the company is focused on producing,
distributing and marketing family-friendly, uplifting, and life-inspiring motion picture entertainment.
</item 29>

<item 30>
Victoria (Australia)
After the founding of the colony of New South Wales in 1788, Australia was divided into an eastern half named New South Wales and a western half named New
Holland, under the administration of the colonial government in Sydney. The first European settlement in the area later known as Victoria was established in
October 1803 under Lieutenant-Governor David Collins at Sullivan Bay on Port Phillip. It consisted of 402 people (5 Government officials, 9 officers of marines,
2 drummers, and 39 privates, 5 soldiers' wives, and a child, 307 convicts, 17 convicts' wives, and 7 children). They had been sent from England in HMS Calcutta
under the command of Captain Daniel Woodriff, principally out of fear that the French, who had been exploring the area, might establish their own settlement and
thereby challenge British rights to the continent.
</item 30>

<item 31>
Madhusudan Mancha
Madhusudan Mancha is an auditorium in Dhakuria, Kolkata, West Bengal, India. It is named after Bengali poet Michael Madhusudan Dutt. This is controlled and
managed by the Information and Cultural Affairs Department, Government of West Bengal. This auditorium is regularly used for theatres. This auditorium is
inaugurated on 12 October 1995 by Jyoti Basu, Chief Minister of West Bengal at that time.
</item 31>

<item 32>
Vero Beach, Florida
City of Vero Beach, Florida City Nickname (s): Hibiscus City Motto (s): Where the Tropics Begin Location in Indian River County and the state of Florida Vero
Beach Location in the United States Vero Beach Vero Beach (the US) Show map of Florida Show map of the US Show all Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿
27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Coordinates: 27 ° 39 ′ N 80 ° 23 ′ W ﻿ / ﻿ 27.650 ° N 80.383 ° W ﻿ / 27.650; - 80.383 Country United States State
Florida County Indian River Settled 1870 Incorporated (Vero) 1919 Incorporated (Vero Beach) 1925 Government Type Commission - Manager Area City 13.34 sq mi
(34.56 km) Land 11.44 sq mi (29.63 km) Water 1.91 sq mi (4.93 km) 14.
</item 32>

<item 33>
Planet E Communications
Planet E Communications is an independent electronic music recording label that started in 1991 in Detroit, Michigan. The label is the brainchild of DJ/Producer
Carl Craig. Evolving from Craig’s desire to have creative independence from the major label industry, Planet E would manage, in a short time, to become one of
the most ground-breaking independent labels in the genre. When a number of independent techno camps entered a stage of dormancy, Planet E consistently released
music that mutated the conventional arrangements of the genre. Planet E has gained its burgeoning success by persistently experimenting with sound, expanding
the genre of electronic music beyond the commonplace landscape it has traveled.
</item 33>

<item 34>
Vijayawada
Vijayawada is a city in the Andhra Pradesh Capital Region, on the banks of River Krishna in Krishna district of the Indian state of Andhra Pradesh. The city is
the third most densely populated in the urban population of built - up areas in the world. Vijayawada is classified as a Y - grade city as per the Sixth Central
Pay Commission. Vijayawada is the commercial headquarters of Andhra Pradesh. It was recognised as a ``Global City of the Future ''by McKinsey Quarterly, which
expected an increase to GDP of $17 billion by 2025.
</item 34>

<item 35>
Immanu El
Immanu El started as a musical experiment in 2004 by 16-year-old Claes Strängberg, who was soon joined by his twin brother Per and friends David Lillberg,
Jonatan Josefsson. After a few concerts in Sweden, supporting such bands as Logh and Loney, Dear, Immanu El was booked to perform at Rookiefestivalen in
Hultsfred, a festival hosted by Hultsfredsfestivalen (Rockparty) - the biggest Swedish music festival at the time and an opportunity for unsigned bands to
perform at a major event. The band released their first demo EP titled "Killerwhale" in 2005, before they signed with Swedish independent record label And the
Sound Records and Japanese label Thomason Sounds (Inpartmaint) in 2006.
</item 35>

<item 36>
Harare
The city was founded in 1890 by the Pioneer Column, a small military force of the British South Africa Company, and named Fort Salisbury after the British prime
minister Lord Salisbury. Company administrators demarcated the city and ran it until Southern Rhodesia achieved responsible government in 1923. Salisbury was
thereafter the seat of the Southern Rhodesian (later Rhodesian) government and, between 1953 and 1963, the capital of the Central African Federation. It
retained the name Salisbury until 1982, when it was renamed Harare on the second anniversary of Zimbabwean independence.
</item 36>

<item 37>
Dhanushkodi Tirtham
Dhanushkodi Tirtham is one of the Tirthas in the island of Rameswaram, Tamil Nadu, India. This is located beside the ghost town of Dhanushkodi at the
easternmost tip of Rameswaram Island. Rama used his bow's (Dhanush) end (Kodi) to break the bridge - Adam's Bridge (hence the name). This bridge was used for
his army to cross over to Lanka for the victorious war against Ravana.
</item 37>

<item 38>
Ira Madiyama
"Ira Madiyama (August Sun)" is set in Sri Lanka during the mid-1990s and tells three simultaneous stories against the backdrop of the country's savage civil war
(1983 – 2009).
</item 38>

<item 39>
Dominion Enterprises
Dominion Enterprises is a Norfolk, Virginia-based media and information services company for the automotive, real estate, and travel industries. It has Internet
and printed media operations. Dominion Enterprises was established in September 2006 by Landmark Media Enterprises (formerly Landmark Communications), following
a division of assets of its predecessor company, Trader Publishing, between shared owners Landmark and Cox Enterprises. In September 2017, Dominion Enterprises
sold ForRent.com to CoStar Group for $350 million in cash and $35 million worth of stock. In May 2017, Dominion Domains, division of Dominion Enterprises,
launched new website servicing the domain name industry.
</item 39>

<item 40>
The Right Stuff Records
The Right Stuff Records is a reissue record label that was part of EMI, which is now owned by Universal Music Group and is based out of Santa Monica,
California.
</item 40>

<item 41>
Central Bus Station Thiruvananthapuram
Central Bus Station (CBS), also called Thampanoor Bus Station, is a bus station in Thiruvananthapuram, Kerala, India. It is located opposite the Trivandrum
Central Railway station at Thampanoor.It has an area of 7.41 acres serving the buses traveling on all routes in Kerala and other inter-state destinations such
as Nagercoil, Kanyakumari, Chennai, Bangalore etc.It is also the headquarters of the Kerala State Road Transport Corporation (KSRTC).
</item 41>

<item 42>
Manoj Bhargava
Manoj Bhargava is an Indian American businessman and philanthropist. He is the founder and CEO of Innovations Ventures LLC (dba Living Essentials LLC), the
company known for producing the 5 - hour Energy drink. By 2012 the brand had grown to do an estimated $1 billion in sales. In 2015, Bhargava pledged 99% of his
net worth to improving the well - being of the world's less fortunate.
</item 42>

<item 43>
Kera railway station
Kera is a station on the VR commuter rail network located in Karamalmi, a district of the city of Espoo in Finland. It is situated between stations Kilo railway
station and Kauniainen railway station. It is located about to the northwest/west of Helsinki Central railway station.
</item 43>

<item 44>
Dell
Dell previously had its headquarters in the Arboretum complex in northern Austin, Texas. In 1989 Dell occupied 127,000 square feet (11,800 m2) in the Arboretum
complex. In 1990, Dell had 1,200 employees in its headquarters. In 1993, Dell submitted a document to Round Rock officials, titled "Dell Computer Corporate
Headquarters, Round Rock, Texas, May 1993 Schematic Design." Despite the filing, during that year the company said that it was not going to move its
headquarters. In 1994, Dell announced that it was moving most of its employees out of the Arboretum, but that it was going to continue to occupy the top floor
of the Arboretum and that the company's official headquarters address would continue to be the Arboretum. The top floor continued to hold Dell's board room,
demonstration center, and visitor meeting room. Less than one month prior to August 29, 1994, Dell moved 1,100 customer support and telephone sales employees to
Round Rock. Dell's lease in the Arboretum had been scheduled to expire in 1994.
</item 44>

<item 45>
Ace Fu Records
Ace Fu Records is an independent record label founded in 1998 by Eric Speck. It is located in Williamsburg, Brooklyn. The label went on indefinite hiatus in
2007.
</item 45>

<item 46>
Thiruvalluvar College of Engineering and Technology
Thiruvalluvar College of Engineering and Technology or popularly known as TCET, located in Vandavasi, Tamil Nadu, India is a private educational institution in
India.
</item 46>

<item 47>
The Mile End Sessions
The Mile End Sessions is the seventh album by solo artist David Usher. It was released on September 14, 2010 and is composed mostly of previously released songs
re-recorded in acoustic arrangements. There were two singles released off the record.
</item 47>

<item 48>
DXAQ-AM
DXAQ (1404 kHz Davao City) Kingdom Radio was a flagship AM station of ACQ-Kingdom Broadcasting Network in the Philippines. The station's studio is located along
Philippine-Japan Friendship Highway, Catitipan in Davao City.
</item 48>

<item 49>
These Are the Vistas
These Are the Vistas was the second studio album released by the jazz trio The Bad Plus, and the band's first album for a major label (Columbia Records). The
album was the listening public's first widespread opportunity to hear the band, which Jim Fusilli of the "Wall Street Journal" called a "jazz power trio with a
rock-and-roll heart." The album features several cover songs: Nirvanas "Smells Like Teen Spirit," Blondies "Heart of Glass," and Aphex Twins "Flim". In November
2009, NPR's "All Songs Considered" selected the album as one of the 50 "most important" recordings of the decade.
</item 49>

<item 50>
New Delhi
The foundation stone of the city was laid by George V, Emperor of India during the Delhi Durbar of 1911. It was designed by British architects, Sir Edwin
Lutyens and Sir Herbert Baker. The new capital was inaugurated on 13 February 1931, by Viceroy and Governor - General of India Lord Irwin.
</item 50>

<item 51>
Devara Naadalli
Devara Naadalli (, "In God's Own Country") is a 2016 Indian Kannada language political thriller film written and directed by B. Suresha, inspired by an article
that appeared on "The Times of India" in 1998, of an incident that occurred in a town in coastal Karnataka. It features an ensemble cast of Prakash Raj, Achyuth
Kumar, Mandya Ramesh and Sihi Kahi Chandru.
</item 51>

<item 52>
Gameface
Gameface is the debut studio album by Filipino pop/R&B singer Jay R, released in the Philippines in August 2003 by Universal Records. He produced the album
together with Ray Brown and Troy Johnson, in partnership with NuLife and his record label. To date, the album has reached Platinum status by the Philippine
Association of the Record Industry (PARI), denoting over 30,000 units sold in the country.
</item 52>

<item 53>
Living Loud
Living Loud was a recording project featuring bass player and songwriter Bob Daisley, Uriah Heep drummer Lee Kerslake, guitarist Steve Morse of Deep Purple and
Cold Chisel singer Jimmy Barnes. Deep Purple keyboards player Don Airey made a guest appearance.
</item 53>

<item 54>
Warner Records
Warner Bros. Records Parent company Warner Music Group Founded March 19, 1958; 60 years ago (1958 - 03 - 19) Founder James Conkling Distributor (s) Self -
distributed (In the US) WEA International (Outside the US) Rhino Entertainment Company (Re-issues) Genre Various Country of origin United States Location
Burbank, California, U.S. Official website warnerbrosrecords.com
</item 54>

<item 55>
Vijay Award for Best Male Playback Singer
The Vijay for Best Male Playback Singer is given by STAR Vijay as part of its annual Vijay Awards ceremony for Tamil (Kollywood) films. The award was first
given in 2007.
</item 55>

<item 56>
Kanye West
On January 5, 2012, West announced his establishment of the creative content company DONDA, named after his late mother Donda West. In his announcement, West
proclaimed that the company would "pick up where Steve Jobs left off"; DONDA would operate as "a design company which will galvanize amazing thinkers in a
creative space to bounce their dreams and ideas" with the "goal to make products and experiences that people want and can afford." West is notoriously secretive
about the company's operations, maintaining neither an official website nor a social media presence. In stating DONDA's creative philosophy, West articulated
the need to "put creatives in a room together with like minds" in order to "simplify and aesthetically improve everything we see, taste, touch, and feel.".
Contemporary critics have noted the consistent minimalistic aesthetic exhibited throughout DONDA creative projects.
</item 56>

<item 57>
Sleaszy Rider Records
Sleaszy Rider Records is an independent record label which was founded in 1999 by Tolis G. Palantzas. The head office of the label is located in Greece. The
label is mainly distributed in Europe by Sony Music/EMI. The label also distributes releases in Greece from numerous labels, including Roadrunner Records, SPV,
and Pagan Records.
</item 57>

<item 58>
Vaikom Padmanabha Pillai
Vaikom Padmanabha Pillai (1767–1809) was a militia leader and military officer of the Kingdom of Travancore (now roughly the Indian state of Kerala). In 1808 he
led an uprising against British control in Travancore. He was captured in 1809 and hanged for his role in the rebellion.
</item 58>

<item 59>
Willem Janszoon
On 18 November 1605, the Duyfken sailed from Bantam to the coast of western New Guinea. After that, Janszoon crossed the eastern end of the Arafura Sea into the
Gulf of Carpentaria, without being aware of the existence of Torres Strait. The Duyfken was actually in Torres Strait in February 1606, a few months before
Spanish explorer Luís Vaz de Torres sailed through it. On 26 February 1606, Janzoon made landfall at the Pennefather River on the western shore of Cape York in
Queensland, near what is now the town of Weipa. This is the first recorded European landfall on the Australian continent. Janszoon proceeded to chart some 320
km (200 mi) of the coastline, which he thought was a southerly extension of New Guinea.
</item 59>

<item 60>
Yala National Park
Yala (යාල) National Park is the most visited and second largest national park in Sri Lanka, bordering the Indian Ocean. The park consists of five blocks, two of
which are now open to the public, and also adjoining parks. The blocks have individual names such as, Ruhuna National Park (Block 1), and Kumana National Park
or 'Yala East' for the adjoining area. It is situated in the southeast region of the country, and lies in Southern Province and Uva Province. The park covers
979 square kilometres (378 sq mi) and is located about 300 kilometres (190 mi) from Colombo. Yala was designated as a wildlife sanctuary in 1900, and, along
with Wilpattu was one of the first two national parks in Sri Lanka, having been designated in 1938. The park is best known for its variety of wild animals. It
is important for the conservation of Sri Lankan elephants, Sri Lankan leopards and aquatic birds.
</item 60>

<item 61>
Tirusulam railway station
Tirusulam railway station is one of the railway stations of the Chennai Beach -- Chengalpattu section of the Chennai Suburban Railway Network. It serves the
neighbourhood of Tirusulam, a suburb of Chennai where the city's airport is located. It is located at a distance of 21 km from Chennai Beach terminus and is
situated on the GST Road across the airport, with an elevation of 20 m above sea level.
</item 61>

<item 62>
Sony Music
In 1960, Columbia/CBS began negotiations with its main international distributor Philips Records with the goal of CBS starting its own global record company.
Philips' acquisition of Mercury Records in the US in 1961 paved the way for this. CBS only had the rights to the Columbia name in North America; therefore the
international arm founded in 1961 and launched in 1962 utilized the "CBS Records" name only, with Philips Records distributing the label in Europe. CBS's
Mexican record company, Discos Columbia, was renamed Discos CBS by 1963.
</item 62>

<item 63>
Guinness Brewery
Originally leased in 1759 to Arthur Guinness at IR £45 (Irish pounds) per year for 9,000 years, St. James' Gate has been the home of Guinness ever since. It
became the largest brewery in Ireland in 1838, and the largest in the world by 1886, with an annual output of 1.2 million barrels. Although no longer the
largest brewery in the world, it is still the largest brewer of stout in the world. The company has since bought out the originally leased property, and during
the 19th and early 20th centuries the brewery owned most of the buildings in the surrounding area, including many streets of housing for brewery employees, and
offices associated with the brewery. The brewery also made all of its own power using its own power plant.
</item 63>

<item 64>
Koothanur
Koothanur is a town situated in the Tiruvarur district of Tamil Nadu, India. The town is located at a distance of 25 kilometres from Tiruvarur. A temple for
Saraswati, the Hindu goddess of learning is situated in this place. Koothanur is the only temple in Tamil Nadu for the goddess Saraswati. Saraswati is
considered as the goddess of knowledge so people believe that if they worship this deity they will become good in knowledge.
</item 64>

<item 65>
The Lost Trident Sessions
The Lost Trident Sessions is a studio album by jazz fusion group the Mahavishnu Orchestra, released on 21 September 1999 through Sony Music Entertainment. It
was originally recorded in June 1973 at Trident Studios but was not released until 26 years later. According to the album's detailed liner notes, in November
1998 Columbia Records producer Bob Belden stumbled upon two quarter-inch tapes in Columbia's Los Angeles vault whilst gathering material for a remastered
reissue of the Mahavishnu Orchestra's 1973 album "Birds of Fire". The tapes were otherwise unlabelled besides the recording location, but upon further
inspection, they were revealed to be the two-track mixes for what would have been the Mahavishnu Orchestra's third studio album at the time.
</item 65>

<item 66>
Sony Music
Sony renamed the record company Sony Music Entertainment (SME) on January 1, 1991, fulfilling the terms set under the 1988 buyout, which granted only a
transitional license to the CBS trademark. The CBS Associated label was renamed Epic Associated. Also on January 1, 1991, to replace the CBS label, Sony
reintroduced the Columbia label worldwide, which it previously held in the United States and Canada only, after it acquired the international rights to the
trademark from EMI in 1990. Japan is the only country where Sony does not have rights to the Columbia name as it is controlled by Nippon Columbia, an unrelated
company. Thus, until this day, Sony Music Entertainment Japan does not use the Columbia trademark for Columbia label recordings from outside Japan which are
issued in Japan. The Columbia Records trademark's rightsholder in Spain was Bertelsmann Music Group, Germany, which Sony Music subsequently subsumed via a 2004
merger, followed by a 2008 buyout.
</item 66>

<item 67>
Sony Music
Doug Morris, who was head of Warner Music Group, then Universal Music, became chairman and CEO of the company on July 1, 2011. Sony Music underwent a
restructuring after Morris' arrival. He was joined by L.A. Reid, who became the chairman and CEO of Epic Records. Under Reid, multiple artists from the Jive
half of the former RCA/Jive Label Group moved to Epic. Peter Edge became the new CEO of the RCA Records unit. The RCA Music Group closed down Arista, J Records
and Jive Records in October 2011, with the artists from those labels being moved to RCA Records.
</item 67>

<item 68>
Sri Lanka Matha
There are differing accounts as to the origin of the Sri Lanka Matha. The most widely held view is that Sri Lankan composer Ananda Samarakoon wrote the music
and lyrics to the song inspired / influenced by Bengali poet Rabindranath Tagore. A minority suggest that Tagore wrote the anthem in full. Some have suggested
that Tagore wrote the music whilst Samarakoon wrote the lyrics. Samarakoon had been a pupil of Tagore at Visva - Bharati University, Santiniketan. After
returning to Ceylon Samarakoon taught music at Mahinda College, Galle. The song, which was then known as Namo Namo Mata, was first sung by students at Mahinda
College. After it was sung by the choir from Musaeus College, Colombo at a public event it became hugely popular in Ceylon and was widely played on radio.
</item 68>

<item 69>
Avatar (band)
On October 24, 2017, Avatar released a new single called ``A Statue of the King '', along with the announcement that they will release their seventh album,``
Avatar Country'', on January 12, 2018. It was also announced the dates of the new Avatar tour, Called ``Avatar Country Tour '', which starts in January 2018 in
North America and arrives in Europe in March of the same year.
</item 69>

<item 70>
Kokkuthoduvai
Kokkuthoduvai or Kokkuththoduvai (pronounced Kokkuth-thodu-vai) is a Town in the Mullaitivu District, Sri Lanka. Some say it translates to
'a-place-where-you-can-touch-the-Egret'. It is located about 30 km South-east of the District capital Mullaitivu. It is a coastal town, located next to Kokkilai
lagoon.
</item 70>

<item 71>
Kuthenkully
Kuthenkully or Kuthenkuli is a village in Tamil Nadu, India. It is in the Radhapuram taluk of Tirunelveli district. It gets its name from "kuthen" which means
the Hindu god Shiva who does "kazhi nadanam" or cosmic dance.
</item 71>

<item 72>
Sony Music
RCA/Jive Label Group CEO Barry Weiss left the company in March 2011 to become the new CEO of Island Def Jam and Universal Republic, which were both part of
Universal Music Group. Weiss had been the RCA/Jive Label Group CEO since 2008 and was head of Jive Records since 1991.
</item 72>

<item 73>
Avani, Kolar
Avani is a small village in Mulabaagilu taluk, Kolara district in Karnataka, India, about ten miles from Kolar Gold Fields. The village is located at 32 km from
Kolara, the district centre and 13 km from Mulabaagilu, the Taluk headquarters. It is a popular location for rock climbing.
</item 73>

<item 74>
New Delhi
The foundation stone of the city was laid by George V, Emperor of India during the Delhi Durbar of 1911. It was designed by British architects, Sir Edwin
Lutyens and Sir Herbert Baker. The new capital was inaugurated on 13 February 1931, by India's Viceroy Lord Irwin.
</item 74>

<item 75>
India Post
India Post A typical Indian Post office in Tamil Nadu Native name India Post भारतीय डाक Type Department under Ministry of Communications of Government of India
Industry Postal services, courier Founded 1 April 1854; 164 years ago (1854 - 04 - 01) Headquarters Dak Bhawan, Sansad Marg, New Delhi - 110001 Number of
locations 155,015 Key people Ananta Narayan Nanda, IPoS, Secretary, Department of Posts & Chairperson, Postal Services Board Director General, Postal Services
Services Letter post, parcel service, EMS, delivery, freight forwarding, third - party logistics, deposit account Revenue ₹129.39 billion (US $1.8 billion)
(2016) Net income ₹- 60.07 billion (US $− 840 million) (2016) Number of employees 448,840 (As of 31 March 2016) Website www.indiapost.gov.in
</item 75>

<item 76>
Hicky's Bengal Gazette
Hicky's Bengal Gazette or the Original Calcutta General Advertiser was an English language weekly newspaper published in Kolkata (then Calcutta), the capital of
British India. It was the first newspaper printed in Asia, and was published for two years, before the East India Company seized the newspaper's types and
printing press. Founded by James Augustus Hicky, a highly eccentric Irishman who had previously spent two years in jail for debt, the newspaper was a strong
critic of the administration of the Governor General Warren Hastings. The newspaper was important for its provocative journalism well before its time and its
fight for free expression in India.
</item 76>

<item 77>
Al Bell
Al Bell (born Alvertis Isbell, March 15, 1940) is an American record producer, songwriter, and record executive. He is best known as having been an executive
and co-owner of Stax Records, based in Memphis, Tennessee, during the latter half of the label's 19-year existence.
</item 77>

<item 78>
DeSoto Records
DeSoto Records is an American record label based in Washington, D.C. Founded in 1989, it is run by Bill Barbot and Kim Coletta, both formerly of the band
Jawbox. It was first founded by members of the band Edsel to release their first single, "My Manacles". Jawbox next used the name DeSoto for their first EP. It
has released over 40 records, 7" singles, CDs, and LP vinyl records. It is distributed by Fontana Distribution.
</item 78>

<item 79>
Saint Helena
In 1657, Oliver Cromwell granted the English East India Company a charter to govern Saint Helena and the following year the company decided to fortify the
island and colonise it with planters. The first governor, Captain John Dutton, arrived in 1659, making Saint Helena one of Britain's oldest colonies outside
North America and the Caribbean. A fort and houses were built. After the Restoration of the English monarchy in 1660, the East India Company received a royal
charter giving it the sole right to fortify and colonise the island. The fort was renamed James Fort and the town Jamestown, in honour of the Duke of York,
later James II of England.
</item 79>

<item 80>
Biltmore Records
Biltmore Records was a United States based record label active from 1949 through 1951. The label was headquartered in New York City. Biltmore Records were often
reissues of recordings no longer in the catalogues of other labels. When RCA Victor found out that Biltmore were making unauthorized reissues of material
originally recorded by Victor, they sued Biltmore, putting Biltmore out of business.
</item 80>

<item 81>
Vijay Eswaran
Vijay Eswaran (born 7 October 1960) is a Malaysian businessman who is the Executive Chairman of the QI Group of Companies, which is headquartered in Hong Kong.
</item 81>

<item 82>
Go Down Records
Go Down Records is an independent record label based in Savignano sul Rubicone, Italy. It was founded by Leonardo Cola and Max Ear, also part of the Italian
band OJM.
</item 82>

<item 83>
Asian Man Records
Asian Man Records is a DIY record label run by Mike Park in Monte Sereno, California. Park started a record label and began releasing music in 1989 under the
name Dill Records, with the Asian Man label established May 1996.
</item 83>

<item 84>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 84>

<item 85>
News World India
News World India Launched August 2015 Owned by F7 Broadcast Pvt. Ltd. Picture format 4: 3 (576i, SDTV) Country India Language Hindi Broadcast area PAN India
Headquarters Film City, Noida, Uttar Pradesh Website (1) (2) (3) Availability Satellite Tata Sky Channel No. 525 Airtel Channel No. 324 Den Channel No. 312 (UP,
UK) Cable DigiCable Channel No. 225 (Mumbai, Maharashtra) InDigital Channel No 380 (Mum, MH) Den Channel No 326 (Mum, MH) JPR Digital Channel No. 185 (Mum, MH)
DIGI Space Channel No. 176 (Mum, MH) SSS Channel No. 172 (Mum, MH) Hathway Channel No. 226 (Mum, MH) Digicable Channel No. 205 (MP Bhopal) Digicable Channel No.
307 (Indore) Digicable Channel No. 225 (Jabalpur)
</item 85>

<item 86>
MCA Records
MCA Records was an American record label owned by MCA Inc., which later gave way to the larger MCA Music Entertainment Group (now Universal Music Group), which
the label was part of until its dissolution in 2003. The label's country division MCA Nashville is a still active imprint of Universal Music Group Nashville.
</item 86>

<item 87>
Pedro Álvares Cabral
Although the previous expedition of Vasco da Gama to India, on its sea route, had recorded signs of land west of the southern Atlantic Ocean (in 1497), Cabral
is regarded as the first captain who ever touched four continents, leading the first expedition that united Europe, Africa, America, and Asia.
</item 87>

<item 88>
Sony Music
In 1964, CBS established its own UK distribution with the acquisition of Oriole Records. EMI continued to distribute Epic and Okeh label material on the
Columbia label in the UK until the distribution deal with EMI expired in 1968 when CBS took over distribution.
</item 88>

<item 89>
Nanjing
As the center of the empire, early-Ming Nanjing had worldwide connections. It was home of the admiral Zheng He, who went to sail the Pacific and Indian Oceans,
and it was visited by foreign dignitaries, such as a king from Borneo (Boni 渤泥), who died during his visit to China in 1408. The Tomb of the King of Boni, with
a spirit way and a tortoise stele, was discovered in Yuhuatai District (south of the walled city) in 1958, and has been restored.
</item 89>

<item 90>
Kirtland Records
In 2003, John Kirtland co-founded Kirtland Records with his wife, The Polyphonic Spree choir member Jenny Kirtland. Kirtland Records leveraged the Bush back
catalog rights to secure a national distribution deal with RED Distribution, which remains the label's distributor. Kirtland Records went on to become the
record label for a number of Texas-based indie bands, including the Burden Brothers, The Polyphonic Spree, Toadies, The Vanished, and Sarah Jaffe.
</item 90>

<item 91>
Spice trade
The first country to attempt to circumnavigate Africa was Portugal, which had, since the early 15th century, begun to explore northern Africa under Henry the
Navigator. Emboldened by these early successes and eyeing a lucrative monopoly on a possible sea route to the Indies the Portuguese first crossed the Cape of
Good Hope in 1488 on an expedition led by Bartolomeu Dias. Just nine years later in 1497 on the orders of Manuel I of Portugal, four vessels under the command
of navigator Vasco da Gama rounded the Cape of Good Hope, continuing to the eastern coast of Africa to Malindi to sail across the Indian Ocean to Calicut, on
the Malabar Coast. in south India -- the capital of the local Zamorin rulers. The wealth of the Indies was now open for the Europeans to explore; the Portuguese
Empire was the earliest European seaborne empire to grow from the spice trade.
</item 91>

<item 92>
Dru Hill
After the group signed to Island Records, the label suggested they change their name from Legacy to Dru Hill after Druid Hill Park, a popular park on the west
side of Baltimore, the name of which is pronounced "Dru Hill" in the local Baltimore accent. A dragon is used as a logo for the group.
</item 92>

<item 93>
Rajyasamacharam
Rajyasamacharam Editor Dr. Herman Gundert First issue June 1847 Final issue December 1850 Company Basal Evangelical Mission society (BMS) Country India Based in
Illikkunnu
</item 93>

<item 94>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 94>

<item 95>
Café Coffee Day
Coffee Day Global Limited Cafe Coffee Day logo Trading name Café Coffee Day Type Subsidiary of Coffee Day Enterprises Limited Traded as BSE: 539436 NSE:
COFFEEDAY (parent company) ISIN INE335K01011 Industry Coffeehouse Founded 1996; 22 years ago (1996) Headquarters Coffee Day Square, Vittal Mallya Road,
Bengaluru, Karnataka, India Number of locations 1,556 (17 October 2015) Area served India, Austria, Czech Republic, Malaysia and Egypt Key people V.G.
Siddhartha (Chairman) Products Coffee Tea Pastries cappuccino beverages Smoothies Revenue ₹13.26 billion (US $210 million) (2015) Number of employees 5000 +
Parent Coffee Day Enterprises Limited Subsidiaries Café Emporio Coffee Day Fresh 'n Ground Coffee Day Xpress Coffee Day Take Away Coffee Day Exports Coffee Day
Perfect Coffee Day Beverages Website www.cafecoffeeday.com
</item 95>

<item 96>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 96>

<item 97>
Sony Music
Sony Music Entertainment Inc. (sometimes known as Sony Music or by the initials, SME) is an American music corporation managed and operated by Sony Corporation
of America (SCA), a subsidiary of Japanese conglomerate Sony Corporation. In 1929, the enterprise was first founded as American Record Corporation (ARC) and, in
1938, was renamed Columbia Recording Corporation, following ARC's acquisition by CBS. In 1966, the company was reorganized to become CBS Records. In 1987, Sony
Corporation of Japan bought the company, and in 1991, renamed it SME. It is the world's second largest recorded music company, after Universal Music Group.
</item 97>

<item 98>
Cork (city)
Cork City is at the heart of industry in the south of Ireland. Its main area of industry is pharmaceuticals, with Pfizer Inc. and Swiss company Novartis being
big employers in the region. The most famous product of the Cork pharmaceutical industry is Viagra. Cork is also the European headquarters of Apple Inc. where
over 3,000 staff are involved in manufacturing, R&D and customer support. Logitech and EMC Corporation are also important IT employers in the area. Three
hospitals are also among the top ten employers in the city (see table below).
</item 98>

<item 99>
Cellius
Cellius (株式会社セリウス "Kabushiki-Gaisha Seriusu"), located in Shibuya, Tokyo, was a computer game developer founded in 2007 as a venture between Sony and Bandai
Namco Holdings. The aim of the company is to "help take share from Microsoft Corp. and Nintendo Co." Sony hopes that the company will make up for the losses it
made during quarter two of its financial year. 'Father of the PlayStation' Ken Kutaragi was announced as CEO.
</item 99>

<item 100>
Hyderabad
Although the city is not particularly noted for theatre and drama, the state government promotes theatre with multiple programmes and festivals in such venues
as the Ravindra Bharati, Shilpakala Vedika and Lalithakala Thoranam. Although not a purely music oriented event, Numaish, a popular annual exhibition of local
and national consumer products, does feature some musical performances. The city is home to the Telugu film industry, popularly known as Tollywood and as of
2012[update], produces the second largest number of films in India behind Bollywood. Films in the local Hyderabadi dialect are also produced and have been
gaining popularity since 2005. The city has also hosted international film festivals such as the International Children's Film Festival and the Hyderabad
International Film Festival. In 2005, Guinness World Records declared Ramoji Film City to be the world's largest film studio.
</item 100>
=== END ITEM id=e82e53b5672bdf1e ===
