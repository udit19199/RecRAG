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

This file has 4 items.

=== ITEM id=98ad9f5050272fae ===
Gold sentences and facts:
Sentence 0: City Image Country Population Year Mexico City Mexico 8,918,653 2015 New York City United States 8,550,405 2015 Los Angeles United States 3,971,883 2015 Toronto Canada 2,826,498 2015 Chicago United States 2,720,546 2015 6 Houston United States 2,296,224 2015 7 Havana Cuba 2,117,625 2015 8 Montreal Canada 1,753,034 2015 9 Ecatepec de Morelos Mexico 1,677,678 2015 10 Philadelphia United States 1,567,442 2015 11 Phoenix United States 1,563,025 2015 12 San Antonio United States 1,469,845 2015 13 Guadalajara Mexico 1,460,148 2015 14 Puebla Mexico 1,437,939 2015 15 San Diego United States 1,394,928 2015 16 Juárez Mexico 1,382,753 2015 17 León Mexico 1,349,224 2015 18 Dallas United States 1,300,092 2015 19 Tijuana Mexico 1,298,475 2015 20 Calgary Canada 1,230,915 2015 21 Tegucigalpa Honduras 1,190,230 2015 22 Zapopan Mexico 1,179,681 2015 23 Monterrey Mexico 1,109,171 2015 24 Managua Nicaragua 1,048,134 2015 25 Nezahualcóyotl Mexico 1,039,867 2015 26 San Jose United States 1,026,908 2015 27 Santo Domingo Dominican Republic 1,007,997 2015 28 Guatemala City Guatemala 994,078 2015 29 Port - au - Prince Haiti 987,310 2015 30 Naucalpan Mexico 970,012 2015 31 Ottawa Canada 956,710 2015 32 Austin United States 931,830 2015 33 Edmonton Canada 899,447 2016 34 Mérida Mexico 892,363 2015 35 Querétaro Mexico 878,931 2015 36 Toluca Mexico 873,536 2015 37 Jacksonville United States 868,031 2015 38 Chihuahua Mexico 867,736 2015 39 San Francisco United States 864,816 2015 40 Indianapolis United States 853,173 2015 41 Columbus United States 850,106 2015 42 Fort Worth United States 833,319 2015 43 Charlotte United States 827,097 2015 44 Hermosillo Mexico 819,999 2015 45 Saltillo Mexico 791,074 2015 46 Aguascalientes Mexico 785,942 2015 47 Mississauga Canada 761,300 2015 48 San Luis Potosí Mexico 759,854 2015 49 Veracruz Mexico 752,171 2015 50 San Pedro Sula Honduras 742,118 2015 51 Santiago de los Caballeros Dominican Republic 723,162 2015 52 Culiacán Mexico 720,798 2015 53 Winnipeg Canada 718,400 2015 54 Mexicali Mexico 717,628 2015 55 Cancún Mexico 711,682 2015 56 Acapulco Mexico 710,261 2015 57 Tlalnepantla Mexico 700,734 2015 58 Seattle United States 684,451 2015 59 Guadalupe Mexico 682,880 2015 60 Denver United States 682,545 2015 61 El Paso United States 681,124 2015 62 Chimalhuacán Mexico 679,811 2015 63 Detroit United States 677,116 2015 64 Washington , D.C. United States 672,228 2015 65 Kingston Jamaica 669,627 2015 66 Boston United States 667,137 2015 67 Tlaquepaque Mexico 664,193 2015 68 Memphis United States 655,770 2015 69 Nashville United States 654,610 2015 70 Torreón Mexico 653,150 2015 71 Vancouver Canada 648,608 2015 72 Portland United States 632,309 2015 73 Reynosa Mexico 631,611 2015 74 Oklahoma City United States 631,346 2015 75 Las Vegas United States 623,747 2015 76 Baltimore United States 621,849 2015 77 Brampton Canada 620,700 2016 78 Louisville United States 615,366 2015 79 Morelia Mexico 608,190 2015 80 Milwaukee United States 600,155 2015 81 Tuxtla Gutiérrez Mexico 598,710 2015 82 Apodaca Mexico 597,207 2015 83 Durango Mexico 590,893 2015 84 Villa Nueva Guatemala 564,686 2015 85 Albuquerque United States 559,121 2015 86 Hamilton Canada 556,359 2015 87 Quebec City Canada 540,994 2015 88 Tonalá Mexico 536,111 2015 89 Tucson United States 531,641 2015 90 Cuautitlán Izcalli Mexico 531,041 2015 91 Surrey Canada 526,004 2015 92 Ciudad López Mateos Mexico 523,296 2015 93 Tultitlán Mexico 520,557 2015 94 Fresno United States 520,052 2015 95 Carrefour Haiti 501,768 2015
  Fact 0.0: Mexico City is a city in Mexico with a population of 8,918,653 in 2015.
  Fact 0.1: New York City is a city in the United States with a population of 8,550,405 in 2015.
  Fact 0.2: Los Angeles is a city in the United States with a population of 3,971,883 in 2015.
  Fact 0.3: Toronto is a city in Canada with a population of 2,826,498 in 2015.
  Fact 0.4: Chicago is a city in the United States with a population of 2,720,546 in 2015.
  Fact 0.5: Houston is a city in the United States, ranked 6th, with a population of 2,296,224 in 2015.
  Fact 0.6: Havana is a city in Cuba, ranked 7th, with a population of 2,117,625 in 2015.
  Fact 0.7: Montreal is a city in Canada, ranked 8th, with a population of 1,753,034 in 2015.
  Fact 0.8: Ecatepec de Morelos is a city in Mexico, ranked 9th, with a population of 1,677,678 in 2015.
  Fact 0.9: Philadelphia is a city in the United States, ranked 10th, with a population of 1,567,442 in 2015.
  Fact 0.10: Phoenix is a city in the United States, ranked 11th, with a population of 1,563,025 in 2015.
  Fact 0.11: San Antonio is a city in the United States, ranked 12th, with a population of 1,469,845 in 2015.
  Fact 0.12: Guadalajara is a city in Mexico, ranked 13th, with a population of 1,460,148 in 2015.
  Fact 0.13: Puebla is a city in Mexico, ranked 14th, with a population of 1,437,939 in 2015.
  Fact 0.14: San Diego is a city in the United States, ranked 15th, with a population of 1,394,928 in 2015.
  Fact 0.15: Juárez is a city in Mexico, ranked 16th, with a population of 1,382,753 in 2015.
  Fact 0.16: León is a city in Mexico, ranked 17th, with a population of 1,349,224 in 2015.
  Fact 0.17: Dallas is a city in the United States, ranked 18th, with a population of 1,300,092 in 2015.
  Fact 0.18: Tijuana is a city in Mexico, ranked 19th, with a population of 1,298,475 in 2015.
  Fact 0.19: Calgary is a city in Canada, ranked 20th, with a population of 1,230,915 in 2015.
  Fact 0.20: Tegucigalpa is a city in Honduras, ranked 21st, with a population of 1,190,230 in 2015.
  Fact 0.21: Zapopan is a city in Mexico, ranked 22nd, with a population of 1,179,681 in 2015.
  Fact 0.22: Monterrey is a city in Mexico, ranked 23rd, with a population of 1,109,171 in 2015.
  Fact 0.23: Managua is a city in Nicaragua, ranked 24th, with a population of 1,048,134 in 2015.
  Fact 0.24: Nezahualcóyotl is a city in Mexico, ranked 25th, with a population of 1,039,867 in 2015.
  Fact 0.25: San Jose is a city in the United States, ranked 26th, with a population of 1,026,908 in 2015.
  Fact 0.26: Santo Domingo is a city in the Dominican Republic, ranked 27th, with a population of 1,007,997 in 2015.
  Fact 0.27: Guatemala City is a city in Guatemala, ranked 28th, with a population of 994,078 in 2015.
  Fact 0.28: Port-au-Prince is a city in Haiti, ranked 29th, with a population of 987,310 in 2015.
  Fact 0.29: Naucalpan is a city in Mexico, ranked 30th, with a population of 970,012 in 2015.
  Fact 0.30: Ottawa is a city in Canada, ranked 31st, with a population of 956,710 in 2015.
  Fact 0.31: Austin is a city in the United States, ranked 32nd, with a population of 931,830 in 2015.
  Fact 0.32: Edmonton is a city in Canada, ranked 33rd, with a population of 899,447 in 2016.
  Fact 0.33: Mérida is a city in Mexico, ranked 34th, with a population of 892,363 in 2015.
  Fact 0.34: Querétaro is a city in Mexico, ranked 35th, with a population of 878,931 in 2015.
  Fact 0.35: Toluca is a city in Mexico, ranked 36th, with a population of 873,536 in 2015.
  Fact 0.36: Jacksonville is a city in the United States, ranked 37th, with a population of 868,031 in 2015.
  Fact 0.37: Chihuahua is a city in Mexico, ranked 38th, with a population of 867,736 in 2015.
  Fact 0.38: San Francisco is a city in the United States, ranked 39th, with a population of 864,816 in 2015.
  Fact 0.39: Indianapolis is a city in the United States, ranked 40th, with a population of 853,173 in 2015.
  Fact 0.40: Columbus is a city in the United States, ranked 41st, with a population of 850,106 in 2015.
  Fact 0.41: Fort Worth is a city in the United States, ranked 42nd, with a population of 833,319 in 2015.
  Fact 0.42: Charlotte is a city in the United States, ranked 43rd, with a population of 827,097 in 2015.
  Fact 0.43: Hermosillo is a city in Mexico, ranked 44th, with a population of 819,999 in 2015.
  Fact 0.44: Saltillo is a city in Mexico, ranked 45th, with a population of 791,074 in 2015.
  Fact 0.45: Aguascalientes is a city in Mexico, ranked 46th, with a population of 785,942 in 2015.
  Fact 0.46: Mississauga is a city in Canada, ranked 47th, with a population of 761,300 in 2015.
  Fact 0.47: San Luis Potosí is a city in Mexico, ranked 48th, with a population of 759,854 in 2015.
  Fact 0.48: Veracruz is a city in Mexico, ranked 49th, with a population of 752,171 in 2015.
  Fact 0.49: San Pedro Sula is a city in Honduras, ranked 50th, with a population of 742,118 in 2015.
  Fact 0.50: Santiago de los Caballeros is a city in the Dominican Republic, ranked 51st, with a population of 723,162 in 2015.
  Fact 0.51: Culiacán is a city in Mexico, ranked 52nd, with a population of 720,798 in 2015.
  Fact 0.52: Winnipeg is a city in Canada, ranked 53rd, with a population of 718,400 in 2015.
  Fact 0.53: Mexicali is a city in Mexico, ranked 54th, with a population of 717,628 in 2015.
  Fact 0.54: Cancún is a city in Mexico, ranked 55th, with a population of 711,682 in 2015.
  Fact 0.55: Acapulco is a city in Mexico, ranked 56th, with a population of 710,261 in 2015.
  Fact 0.56: Tlalnepantla is a city in Mexico, ranked 57th, with a population of 700,734 in 2015.
  Fact 0.57: Seattle is a city in the United States, ranked 58th, with a population of 684,451 in 2015.
  Fact 0.58: Guadalupe is a city in Mexico, ranked 59th, with a population of 682,880 in 2015.
  Fact 0.59: Denver is a city in the United States, ranked 60th, with a population of 682,545 in 2015.
  Fact 0.60: El Paso is a city in the United States, ranked 61st, with a population of 681,124 in 2015.
  Fact 0.61: Chimalhuacán is a city in Mexico, ranked 62nd, with a population of 679,811 in 2015.
  Fact 0.62: Detroit is a city in the United States, ranked 63rd, with a population of 677,116 in 2015.
  Fact 0.63: Washington, D.C. is a city in the United States, ranked 64th, with a population of 672,228 in 2015.
  Fact 0.64: Kingston is a city in Jamaica, ranked 65th, with a population of 669,627 in 2015.
  Fact 0.65: Boston is a city in the United States, ranked 66th, with a population of 667,137 in 2015.
  Fact 0.66: Tlaquepaque is a city in Mexico, ranked 67th, with a population of 664,193 in 2015.
  Fact 0.67: Memphis is a city in the United States, ranked 68th, with a population of 655,770 in 2015.
  Fact 0.68: Nashville is a city in the United States, ranked 69th, with a population of 654,610 in 2015.
  Fact 0.69: Torreón is a city in Mexico, ranked 70th, with a population of 653,150 in 2015.
  Fact 0.70: Vancouver is a city in Canada, ranked 71st, with a population of 648,608 in 2015.
  Fact 0.71: Portland is a city in the United States, ranked 72nd, with a population of 632,309 in 2015.
  Fact 0.72: Reynosa is a city in Mexico, ranked 73rd, with a population of 631,611 in 2015.
  Fact 0.73: Oklahoma City is a city in the United States, ranked 74th, with a population of 631,346 in 2015.
  Fact 0.74: Las Vegas is a city in the United States, ranked 75th, with a population of 623,747 in 2015.
  Fact 0.75: Baltimore is a city in the United States, ranked 76th, with a population of 621,849 in 2015.
  Fact 0.76: Brampton is a city in Canada, ranked 77th, with a population of 620,700 in 2016.
  Fact 0.77: Louisville is a city in the United States, ranked 78th, with a population of 615,366 in 2015.
  Fact 0.78: Morelia is a city in Mexico, ranked 79th, with a population of 608,190 in 2015.
  Fact 0.79: Milwaukee is a city in the United States, ranked 80th, with a population of 600,155 in 2015.
  Fact 0.80: Tuxtla Gutiérrez is a city in Mexico, ranked 81st, with a population of 598,710 in 2015.
  Fact 0.81: Apodaca is a city in Mexico, ranked 82nd, with a population of 597,207 in 2015.
  Fact 0.82: Durango is a city in Mexico, ranked 83rd, with a population of 590,893 in 2015.
  Fact 0.83: Villa Nueva is a city in Guatemala, ranked 84th, with a population of 564,686 in 2015.
  Fact 0.84: Albuquerque is a city in the United States, ranked 85th, with a population of 559,121 in 2015.
  Fact 0.85: Hamilton is a city in Canada, ranked 86th, with a population of 556,359 in 2015.
  Fact 0.86: Quebec City is a city in Canada, ranked 87th, with a population of 540,994 in 2015.
  Fact 0.87: Tonalá is a city in Mexico, ranked 88th, with a population of 536,111 in 2015.
  Fact 0.88: Tucson is a city in the United States, ranked 89th, with a population of 531,641 in 2015.
  Fact 0.89: Cuautitlán Izcalli is a city in Mexico, ranked 90th, with a population of 531,041 in 2015.
  Fact 0.90: Surrey is a city in Canada, ranked 91st, with a population of 526,004 in 2015.
  Fact 0.91: Ciudad López Mateos is a city in Mexico, ranked 92nd, with a population of 523,296 in 2015.
  Fact 0.92: Tultitlán is a city in Mexico, ranked 93rd, with a population of 520,557 in 2015.
  Fact 0.93: Fresno is a city in the United States, ranked 94th, with a population of 520,052 in 2015.
  Fact 0.94: Carrefour is a city in Haiti, ranked 95th, with a population of 501,768 in 2015.

Retrieved items:
<item 1>
List of cities in the Americas by year of foundation
List of cities in the Americas by year of foundation - wikipedia List of cities in the Americas by year of foundation Jump to : navigation , search This article
needs additional citations for verification . Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged
and removed . ( February 2008 ) ( Learn how and when to remove this template message ) This is a list of cities in the Americas ( South , Central and North ) by
founding year and present - day country . Year City State , province , dept. , etc .
</item 1>

<item 2>
List of North American cities by population
207 2015 83 Durango Mexico 590,893 2015 84 Villa Nueva Guatemala 564,686 2015 85 Albuquerque United States 559,121 2015 86 Hamilton Canada 556,359 2015 87
Quebec City Canada 540,994 2015 88 Tonalá Mexico 536,111 2015 89 Tucson United States 531,641 2015 90 Cuautitlán Izcalli Mexico 531,041 2015 91 Surrey Canada
526,004 2015 92 Ciudad López Mateos Mexico 523,296 2015 93 Tultitlán Mexico 520,557 2015 94 Fresno United States 520,052 2015 95 Carrefour Haiti 501,768 2015
See also ( edit ) List of cities in Canada List of cities in Mexico List of the 100 largest municipalities in Canada by population List of United States cities
by population Notes ( edit ) Jump up ^ Population estimate is that of the federal entity known since 2016 as Ciudad de México and previously as the Distrito
Federal .
</item 2>

<item 3>
List of North American cities by population
The City of Indianapolis comprises all of Marion County except the other incorporated municipalities within the county . See Indianapolis ( balance ) . Jump up
^ The administration of Veracruz is divided between the municipalities of Veracruz and Boca del Río . The population estimates of the two municipalities have
been combined . Jump up ^ Nashville is a consolidated city - county . The population given is for the entire city - county , excluding other incorporated places
lying within the city - county limits . See Nashville - Davidson ( balance ) , Tennessee . Jump up ^ The City of Louisville , Kentucky , and Jefferson County ,
Kentucky , are separate entities with a single consolidated city -- county government . The City of Louisville comprises all of Jefferson County except the
other incorporated municipalities within the county . See Louisville / Jefferson County metro government ( balance ) , Kentucky . Jump up ^ Population estimate
is that of the Hamilton census division , which consists solely of the City of Hamilton . References ( edit ) ^ Jump up to : `` Encuesta Intercensal 2015 :
Presentación de resultados '' ( PDF ) . INEGI . p. 5 .
</item 3>

<item 4>
List of North American cities by population
^ Jump up to : Population estimate has a reference date of March 15 , 2015 . Jump up ^ Population estimate is that of the Toronto census division , which
consists solely of the City of Toronto . ^ Jump up to : Population estimate is that of the entire municipio . ^ Jump up to : Population estimate is that of the
cabecera municipal ( municipal seat ) . Jump up ^ Population from municipal census based on a census date of April 1 , 2015 . In April 2016 Calgary 's annual
municipal census reported a population of 1,235,171 . Jump up ^ The administration of Naucalpan is divided between the municipalities of Naucalpan and
Huixquilucan . The population projections for each portion of the city have been combined . Jump up ^ Population estimate is that of the Ottawa census division
, which consists solely of the City of Ottawa . Jump up ^ Population from municipal census based on a census date of April 1 , 2016 . Jump up ^ The City of
Indianapolis , Indiana , and Marion County , Indiana , are separate entities with a single consolidated city -- county government .
</item 4>

<item 5>
The ten most populous countries listed are China (1.391 billion; 18.3%), India (1.331 billion; 17.5%), the United States (327 million; 4.29%), Indonesia (262
million; 3.43%), Pakistan (211 million; 2.77%), Brazil (209 million; 2.74%), Nigeria (189 million; 2.47%), Bangladesh (164 million; 2.16%), Russia (147 million;
1
</item 5>

<item 6>
List of North American cities by population
437,939 2015 15 San Diego United States 1,394,928 2015 16 Juárez Mexico 1,382,753 2015 17 León Mexico 1,349,224 2015 18 Dallas United States 1,300,092 2015 19
Tijuana Mexico 1,298,475 2015 20 Calgary Canada 1,230,915 2015 21 Tegucigalpa Honduras 1,190,230 2015 22 Zapopan Mexico 1,179,681 2015 23 Monterrey Mexico
1,109,171 2015 24 Managua Nicaragua 1,048,134 2015 25 Nezahualcóyotl Mexico 1,039,867 2015 26 San Jose United States 1,026,908 2015 27 Santo Domingo Dominican
Republic 1,007,997 2015 28 Guatemala City Guatemala 994,078 2015 29 Port - au - Prince Haiti 987,310 2015 30 Naucalpan Mexico 970,
</item 6>

<item 7>
List of North American cities by population
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 7>

<item 8>
Beijing
1974 : Tehran 1978 : Bangkok 1982 : Delhi 1986 : Seoul 1990 : Beijing 1994 : Hiroshima 1998 : Bangkok 2002 : Busan 2006 : Doha 2010 : Guangzhou 2014 : Incheon
2018 : Jakarta / Palembang 2022 : Hangzhou Winter 1986 : Sapporo 1990 : Sapporo 1996 : Harbin 1999 : Kangwon 2003 : Aomori 2007 : Changchun 2011 : Astana -
Almaty 2017 : Sapporo Host cities of the IAAF World Championships in Athletics 1983 : Helsinki 1987 : Rome 1991 : Tokyo 1993 : Stuttgart 1995 : Gothenburg 1997
: Athens 1999 : Seville 2001 : Edmonton 2003 : Saint - Denis 2005 : Helsinki 2007 : Osaka 2009 : Berlin 2011 : Daegu 2013 : Moscow 2015 : Beijing 2017 : London
2019 : Doha 2021 : Eugene World 's twenty most populous metropolitan areas 1 Tokyo -
</item 8>

<item 9>
List of North American cities by population
List of North American cities by Population - wikipedia List of North American cities by Population Jump to : navigation , search For the majority of cities in
North America , the most recent official population census results , estimates or short - term projections date to 2015 . This list compiles figures for all
North American cities with a population within city limits exceeding 500,000 that year . These figures do not reflect the population of the urban agglomeration
or metropolitan area which typically do not coincide with the administrative boundaries of the city . They refer to mid-2015 populations with the following
exceptions : Mexican cities , whose figures derive from the 2015 Intercensal Survey conducted by INEGI with a reference date of 15 March 2015 ; Calgary , whose
2015 municipal census had a reference date of April 1 ; Edmonton , which conducted municipal censuses in April 2014 and April 2016 but has not reported an
intercensal estimate of its 2015 population . The April 2016 census result is given instead .
</item 9>

<item 10>
List of cities in the Americas by year of foundation
Accessed June 15 , 2007 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=List_of_cities_in_the_Americas_by_year_of_foundation&oldid=827768739 ''
Categories : Timelines of North American history United States history - related lists Historical geography Lists of cities in the Americas Lists of cities in
the United States Hidden categories : All articles with unsourced statements Articles with unsourced statements from December 2008 All articles with dead
external links Articles with dead external links from June 2016 CS1 maint : Unfit url Articles needing additional references from February 2008 All articles
needing additional references Talk About Wikipedia Add links This page was last edited on 26 February 2018 , at 16 : 49 . Text is available under the Creative
Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a
registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 10>

<item 11>
List of North American cities by population
Retrieved 2016 - 05 - 01 . ( hide ) World 's largest cities City proper World ( Capitals ) Americas ( North Latin Central South ) Asia ( Arab world ASEAN Arabia
Far East ) Europe ( European Union Nordic ) Metropolitan area World Americas ( North South West Indies ) Europe ( European Union Nordic ) Asia Africa
Transborder Aggregate urban area † World Europe ( European Union Nordic ) Asia Urban agglomeration † North America Europe ( European Union ) Asia Historical
World Europe Related articles Global city Megacity Megalopolis Conurbation Suburbs † Aggregate urban areas are entire continuous built - up areas , grouping
together contiguous cities ( known as conurbations ) , whereas urban agglomerations are the built - up areas of individual cities . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=List_of_North_American_cities_by_population&oldid=822737139 '' Categories : Lists of cities by population Lists of
cities in the Americas North America - related lists Cities in North America Talk Contents About Wikipedia Español اردو 中文 Edit links This page was last edited
on 28 January 2018 , at 05 : 43 .
</item 11>

<item 12>
A chronological catalog of continuously inhabited cities in the Americas, founded from 1680 to 1970, across North, Central and South America and the Caribbean.
It lists each city’s founding year, region and country, with notes on origins, former names, settlement histories, and later municipal or city status. Entries
range from Philadelphia, Curitiba and Port of Spain to Chicago, Vancouver, Brasília, Belmopan and Cancún. Brazil, the United States and Canada feature
especially often
</item 12>

<item 13>
Beijing
The Beijing Capital International Airport has been the second busiest in the world by passenger traffic since 2010 , and , as of 2016 , the city 's subway
network is the busiest and second longest in the world , after Shanghai 's subway system . The city 's history dates back three millennia . As the last of the
Four Great Ancient Capitals of China , Beijing has been the political center of the country for much of the past eight centuries . With mountains surrounding
the inland city on three sides , in addition to the old inner and outer city walls , Beijing was strategically poised and developed to be the residence of the
emperor and thus was the perfect location for the imperial capital . Beijing was the largest city in the world by population for much of the second millennium
A.D. The city is renowned for its opulent palaces , temples , parks , gardens , tombs , walls and gates . Its art treasures and universities have made it center
of culture and art in China . Encyclopædia Britannica notes that `` few cities in the world have served for so long as the political headquarters and cultural
centre of an area as immense as China . ''
</item 13>

<item 14>
The figures list populations for regions and major countries/cities, including Moscow, the United States and New York, Brazil and São Paulo, Australia and
Sydney, and Antarctica’s variable seasonal population (about 1,200 at McMurdo). From 2010 to 2015, world population grew by 420 million: Africa +142m, Asia
+223m, Europe +3m, Latin America/Caribbean +35m, Northern America +14m, and Oceania +
</item 14>

<item 15>
The list ranks 95 North American cities with more than 500,000 residents within city limits, using mostly mid-2015 census figures, estimates, or projections; it
excludes metro-area populations. Mexico’s figures use the March 15, 2015 intercensal survey. Calgary uses an April 2015 municipal census; Edmonton uses its
April 2016 census (899,447). Mexico City leads with 8,918,653, followed by New York (8,550
</item 15>

<item 16>
List of North American cities by population
The April 2016 census result is given instead . Contents ( hide ) 1 List 2 See also 3 Notes 4 References List ( edit ) City Image Country Population Year Mexico
City Mexico 8,918,653 2015 New York City United States 8,550,405 2015 Los Angeles United States 3,971,883 2015 Toronto Canada 2,826,498 2015 Chicago United
States 2,720,546 2015 6 Houston United States 2,296,224 2015 7 Havana Cuba 2,117,625 2015 8 Montreal Canada 1,753,034 2015 9 Ecatepec de Morelos Mexico
1,677,678 2015 10 Philadelphia United States 1,567,442 2015 11 Phoenix United States 1,563,025 2015 12 San Antonio United States 1,469,845 2015 13 Guadalajara
Mexico 1,460,148 2015 14 Puebla Mexico 1,437,939 2015 15 San Diego United States 1,394,
</item 16>

<item 17>
List of North American cities by population
310 2015 30 Naucalpan Mexico 970,012 2015 31 Ottawa Canada 956,710 2015 32 Austin United States 931,830 2015 33 Edmonton Canada 899,447 2016 34 Mérida Mexico
892,363 2015 35 Querétaro Mexico 878,931 2015 36 Toluca Mexico 873,536 2015 37 Jacksonville United States 868,031 2015 38 Chihuahua Mexico 867,736 2015 39 San
Francisco United States 864,816 2015 40 Indianapolis United States 853,173 2015 41 Columbus United States 850,106 2015 42 Fort Worth United States 833,319 2015
43 Charlotte United States 827,097 2015 44 Hermosillo Mexico 819,999 2015 45 Saltillo Mexico 791,074 2015 46 Aguascalientes Mexico 785,942 2015 47 Mississauga
Canada 761,300 2015 48 San Luis Potosí Mexico 759,
</item 17>

<item 18>
List of North American cities by population
C. United States 672,228 2015 65 Kingston Jamaica 669,627 2015 66 Boston United States 667,137 2015 67 Tlaquepaque Mexico 664,193 2015 68 Memphis United States
655,770 2015 69 Nashville United States 654,610 2015 70 Torreón Mexico 653,150 2015 71 Vancouver Canada 648,608 2015 72 Portland United States 632,309 2015 73
Reynosa Mexico 631,611 2015 74 Oklahoma City United States 631,346 2015 75 Las Vegas United States 623,747 2015 76 Baltimore United States 621,849 2015 77
Brampton Canada 620,700 2016 78 Louisville United States 615,366 2015 79 Morelia Mexico 608,190 2015 80 Milwaukee United States 600,155 2015 81 Tuxtla Gutiérrez
Mexico 598,710 2015 82 Apodaca Mexico 597,207 2015 83 Durango Mexico 590,
</item 18>

<item 19>
List of North American cities by population
300 2015 48 San Luis Potosí Mexico 759,854 2015 49 Veracruz Mexico 752,171 2015 50 San Pedro Sula Honduras 742,118 2015 51 Santiago de los Caballeros Dominican
Republic 723,162 2015 52 Culiacán Mexico 720,798 2015 53 Winnipeg Canada 718,400 2015 54 Mexicali Mexico 717,628 2015 55 Cancún Mexico 711,682 2015 56 Acapulco
Mexico 710,261 2015 57 Tlalnepantla Mexico 700,734 2015 58 Seattle United States 684,451 2015 59 Guadalupe Mexico 682,880 2015 60 Denver United States 682,545
2015 61 El Paso United States 681,124 2015 62 Chimalhuacán Mexico 679,811 2015 63 Detroit United States 677,116 2015 64 Washington , D.C. United States 672,228
2015 65 Kingston Jamaica 669,
</item 19>

<item 20>
Beijing
: Doha 2021 : Eugene World 's twenty most populous metropolitan areas 1 Tokyo - Yokohama 2 Shanghai 3 Jakarta 4 Delhi 5 Seoul - Incheon 6 Karachi 7 Guangzhou 8
Beijing 9 Shenzhen 7 Mexico City 11 São Paulo 12 Lagos 13 Mumbai 14 Cairo 15 New York 16 Osaka 17 Moscow 18 Wuhan 19 Chengdu 20 Dhaka World 's fifty most -
populous urban areas Tokyo -- Yokohama ( Keihin ) Jakarta ( Jabodetabek ) Delhi Manila ( Metro Manila ) Seoul -- Incheon ( Sudogwon ) Shanghai Karachi Beijing
New York City Guangzhou -- Foshan ( Guangfo ) São Paulo Mexico City ( Valley of Mexico ) Mumbai Osaka -- Kobe -- Kyoto ( Keihanshin ) Moscow Dhaka Greater Cairo
Los Angeles Bangkok Kolkata Greater Buenos Aires Tehran Istanbul Lagos Shenzhen Rio de Janeiro Kinshasa Tianjin Paris Lima Chengdu Greater London Nagoya (
Chūkyō ) Lahore Chennai Bangalore Chicago Bogotá Ho Chi Minh City Hyderabad Dongguan Johannesburg Wuhan Taipei - Taoyuan Hangzhou Hong Kong Chongqing Ahmedabad
Kuala Lumpur ( Klang Valley ) Quanzhou VIAF
</item 20>
=== END ITEM id=98ad9f5050272fae ===

=== ITEM id=b340a78cc5043486 ===
Gold sentences and facts:
Sentence 0:  Related fields of study include Islamic philosophy and Sufism.
  Fact 0.0: Related fields of study include Islamic philosophy.
  Fact 0.1: Related fields of study include Sufism.
Sentence 1: Sufism or Taṣawwuf (Arabic: الْتَّصَوُّف [sect]; personal noun: صُوفِيّ - "ṣūfiyy"/ "ṣūfī", مُتَصَوّف - "mutaṣawwūf"), which is often defined as "Islamic mysticism", "the inward dimension of Islam", or "the phenomenon of mysticism within Islam", is a mystical trend in Islam "characterized ... [by particular] values, ritual practices, doctrines and institutions" which began very early on in Islamic history and which represents "the main manifestation and the most important and central crystallization of" mystical practice in Islam.
  Fact 1.0: Sufism is also called Taṣawwuf.
  Fact 1.1: The Arabic name for Sufism is الْتَّصَوُّف [sect].
  Fact 1.2: The personal noun for a Sufi is صُوفِيّ, transliterated as 'ṣūfiyy' or 'ṣūfī'.
  Fact 1.3: The personal noun mutaṣawwūf is مُتَصَوّف.
  Fact 1.4: Sufism is often defined as 'Islamic mysticism'.
  Fact 1.5: Sufism is often defined as 'the inward dimension of Islam'.
  Fact 1.6: Sufism is often defined as 'the phenomenon of mysticism within Islam'.
  Fact 1.7: Sufism is a mystical trend in Islam.
  Fact 1.8: Sufism is characterized by particular values, ritual practices, doctrines and institutions.
  Fact 1.9: Sufism began very early on in Islamic history.
  Fact 1.10: Sufism represents the main manifestation of mystical practice in Islam.
  Fact 1.11: Sufism represents the most important and central crystallization of mystical practice in Islam.

Retrieved items:
<item 1>
Irfan
In Islam, ‘Irfaan (Arabic/Persian/Urdu: عرفان ; Turkish: "İrfan" ), also spelt "Irfaan" and "Erfan", literally ‘knowledge, awareness, wisdom’, is gnosis.

 Islamic mysticism can be considered as a vast range that engulfs theoretical and practical and conventional mysticism and has been intertwined with sufism and
in some cases they are assumed identical.

 however Islamic mysticism is assumed as one of the Islamic sciences alongside theology and philosophy.

 Islamic’s mysticism is cognition and knowledge that love has been intertwined through it with structure of revelation in Islam.
</item 1>

<item 2>
Moinuddin Chishti
Chishtī Muʿīn al-Dīn Ḥasan Sijzī (1142–1236 CE), known more commonly as Muʿīn al-Dīn Chishtī or Moinuddin Chishti, or reverently as a Shaykh Muʿīn al-Dīn or
Hazrat Muʿīn al-Dīn or Khwājā Muʿīn al-Dīn by South Asian Muslims, was a Persian Muslim preacher, ascetic, religious scholar, philosopher, and mystic from
Sistan, who eventually ended up settling in the Indian subcontinent in the early 13th-century, where he promulgated the famous Chishtiyya order of Sunni
mysticism.

 This particular "tariqa" (order) became the dominant Muslim spiritual group in medieval India and many of the most beloved and venerated Indian Sunni saints
were Chishti in their affiliation, including Nizamuddin Awliya (d. 1325) and Amir Khusrow (d. 1325).
</item 2>

<item 3>
Umar Ibn Abi Rabi'ah
'Umar ibn Abi Rabi'ah al-Makhzumi (November 644, Mecca – 712/719, Mecca, full name: Abū ’l-Khattāb Omar Ibn Abd Allah Ibn Abi Rabia Ibn al-Moghaira Ibn Abd
Allah Ibn Omar Ibn Makhzūm Ibn Yakaza Ibn Murra al-Makhzūmi) was an Arabic poet.

 He was born into a wealthy family of the Quraish tribe of Mecca, his father being Abd Allah and his mother Asmā bint Mukharriba.

 He was characterised by the biographer Ibn Khallikan as 'the best poet ever produced by the tribe of Koraish'.
</item 3>

<item 4>
Animality studies
Animality studies is an emerging interdisciplinary academic field focused on the cultural study of animals and animality.

 It can be distinguished from animal studies and critical animal studies by its resistance to animal rights or animal welfare as an explicit justification for
work in this field.

 According to Michael Lundblad, "If animal studies can be seen as work that explores representations of animality and related discourses with an emphasis on
advocacy for nonhuman animals, animality studies becomes work that emphasizes the history of animality in relation to human cultural studies, without an
explicit call for nonhuman advocacy."
</item 4>

<item 5>
A Hidden Treasure
Hidden Treasure (Arabic: کنزاً مخفیاً‎ ‎ ) is a Hadith Qudsi that has a very prominent role in Islamic mysticism and Islamic philosophy.
</item 5>

<item 6>
Dawud Tai
Abu Solaiman Dawud ibn Nosair al-Ta’i, usually referred to as Dawud Tai, (died between 777 and 782) was a Islamic scholar and Sufi mystic.

 His disciples included many influential personalities of Islamic mysticism, e.g., Maruf Karkhi and Ahmad al-Buni.
</item 6>

<item 7>
Sufism
Sufism or Taṣawwuf (Arabic: الْتَّصَوُّف [sect]; personal noun: صُوفِيّ - "ṣūfiyy"/ "ṣūfī", مُتَصَوّف - "mutaṣawwūf"), which is often defined as "Islamic
mysticism", "the inward dimension of Islam", or "the phenomenon of mysticism within Islam", is a mystical trend in Islam "characterized ... [by particular]
values, ritual practices, doctrines and institutions" which began very early on in Islamic history and which represents "the main manifestation and the most
important and central crystallization of" mystical practice in Islam.

 Although the overwhelming majority of Sufis, both pre-modern and modern, have been adherents of Sunni Islam, there nevertheless also developed certain strands
of Sufi practice within the ambit of Shia Islam during the late medieval period.
</item 7>

<item 8>
Alan Kamil
Alan C. "Al" Kamil is an American experimental psychologist.

 He is the Director, School of Biological Sciences and George Holmes Professor of Biological Sciences and Psychology at the University of Nebraska, Lincoln.

 Kamil's work focusses on the evolution of memory and adaptive specializations of learning in many animal species, especially the Clark's nutcracker and other
birds.

 Kamil has published peer reviewed articles on both theoretical aspects of comparative psychology and animal cognition, and on empirical studies of animal
learning and memory.

 In 2013 Kamil was honoured by the Comparative Cognition Society for his contributions to the study of animal cognition.
</item 8>

<item 9>
Eenasul Fateh (Aladin, b. 1959) is a Bangladeshi-British magician and cultural practitioner. “Abdāl” denotes saintly figures in Islamic mysticism. Dawud Tai (d.
777–782) was a Sufi scholar; Muhammad ibn Thaleb a 15th-century Persian physician. Ibn al-Khatib (1313–1374) was a Granada-born Moroccan polymath. Da’ud Abu
</item 9>

<item 10>
Subjects include the 1348 Yuan Stele of Sulaiman at Mogao, honoring its prince-benefactor and bearing “Om mani padme hum” in six scripts; Tang warlord Feng
Xingxi (“Green Face”); Ming poet and Southern Ming loyalist Xia Yunyi, who died by suicide; Sudan’s Muslim, Arabic-speaking Fezara (~200,000); Lebanon’s
influential, relatively free media; Caucasian almaz folklore and possible Mongolian origins; Angola and Lu
</item 10>

<item 11>
Reynold A. Nicholson
Reynold Alleyne Nicholson, or R. A. Nicholson (18 August 1868 – 27 August 1945), was an eminent English orientalist, scholar of both Islamic literature and
Islamic mysticism and widely regarded as one of the greatest Rumi (Mevlana or Mawlana) scholars and translators in the English language.
</item 11>

<item 12>
Syed Salahudeen leads Hizb-ul-Mujahideen and the United Jihad Council, advocates violent resistance in Kashmir, and was designated a U.S. global terrorist in
2017. Moinuddin Chishti (1142–1236), a Persian Sufi preacher, established the influential Chishtiyya order in India and welcomed devotional music. The text also
describes a Pakistani Sufi figure, Baba Jee Sahib; the mystical concepts of
</item 12>

<item 13>
Ovamir Anjum
Ovamir Anjum is the Imam Khattab Chair of Islamic Studies at the Department of Philosophy, University of Toledo.

 He studies the connections between theology, ethics, politics, and law in classical and medieval Islam, with a subfocus on its comparisons with western
thought.

 Related fields of study include Islamic philosophy and Sufism.
</item 13>

<item 14>
Moinuddin Chishti
1325) and Amir Khusrow (d. 1325).

 As such, Muʿīn al-Dīn Chishtī's legacy rests primarily on his having been "one of the most outstanding figures in the annals of Islamic mysticism."

 Additionally, Muʿīn al-Dīn Chishtī is also notable for having been one of the first major Islamic mystics to formally allow his followers to incorporate the
"use of music" in their devotions, liturgies, and hymns to God, which he did so in order to make the foreign Arab faith more relatable to the indigenous peoples
who had recently entered the religion or whom he sought to convert.
</item 14>

<item 15>
Abdal
Abdāl ("lit": substitutes, but which can also mean "generous" ["karīm"] and "noble" ["sharīf"]) is a term used in Islamic metaphysics and Islamic mysticism,
both Sunni and Shiite, to refer to a particularly important group of God's saints.

 In the tradition of Sunni Islam in particular, the concept attained an especially important position in the writings of the Sunni mystics and theologians,
whence it appears in the works of Sunni authorities as diverse as Abu Talib al-Makki (d. 956), Ali Hujwiri (d. 1072), Ibn Asakir (d. 1076), Khwaja Abdullah
Ansari (d. 1088), and Ibn Khaldun (d. 1406).
</item 15>

<item 16>
Madonna Studies
Madonna Studies is a term which has been used to refer to a development of a field in several studios since late 1980s.

 One writer described the "institutionalization of a major subdivision of American media studies into Madonna studies".

 The field related to the study of and interpretation of the work of American pop musician Madonna using an interdisciplinary approach incorporating cultural
studies and media studies.

 A notable compendium of essays titled "The Madonna Connection" was published in 1992.

 Controversy over this field of study stemmed from discussions over the intellectual worth of pursuing academic inquiry into a pop musician, with some arguing
the field was nothing more than pop cultural commentary.
</item 16>

<item 17>
Inderpal Grewal
Inderpal Grewal is a professor of Women's, Gender and Sexuality Studies at Yale University, and a key figure in the academic discipline of women's studies.

 She is an influential feminist scholar whose research interests include transnational and postcolonial feminist theory; feminism and human rights;
nongovernmental organizations and theories of civil society and citizenship; law and subjectivity; travel and mobility and South Asian cultural studies.

 Together with Caren Kaplan, Grewal is best known for her work as a founder of the field of transnational feminist cultural studies or transnational feminism.

 She has served on the Editorial and Advisory Boards of core journals in the field of feminist cultural studies, Women's Studies Quarterly; Jouvert: Journal of
Postcolonial Studies and Meridians: feminisms, race, transnationalism.

 She is also one of three series editors for the "New Wave in Women's Studies" book series published by Duke University Press.

, and blogs about gender issues for the Huffington Post.
</item 17>

<item 18>
Omid Safi
Omid Safi is an American Professor of Asian and Middle Eastern Studies at Duke University, where he is the Director of Duke Islamic Studies Center, and a
columnist for On Being.

 Dr. Safi specializes in Islamic mysticism (Sufism), contemporary Islamic thought and medieval Islamic history.

 He has served on the board of the Pluralism project at Harvard University and is the co-chair of the steering committee for the Study of Islam and the Islamic
Mysticism Group at the American Academy of Religion.

 Before joining Duke University, Dr. Safi was a professor at the University of North Carolina Chapel Hill.
</item 18>

<item 19>
Lawrencepur, Punjab, Pakistan
Hazrat Baba Jee Sahib is Qutb, Qutb of this time, Sufi Mystic ( Islamic mysticism ), Wali of Allah , acknowledged by various Islamic Scholars, Sufi Masters ,
Sufi Saints from all over the world.
</item 19>

<item 20>
Ocimum
Ocimum is a genus of aromatic annual and perennial herbs and shrubs in the family Lamiaceae, native to the tropical and warm temperate regions of all 6
inhabited continents, with the greatest number of species in Africa.

 Its best known species are the cooking herb Cooking basil, "O. basilicum" and the medicinal herb Tulsi (holy basil), "O. tenuiflorum".
</item 20>
=== END ITEM id=b340a78cc5043486 ===

=== ITEM id=c6f67b283ca8d3d7 ===
Gold sentences and facts:
Sentence 0: The Bishop of Ely is the ordinary of the Church of England Diocese of Ely in the Province of Canterbury.
  Fact 0.0: The Bishop of Ely is the ordinary of the Diocese of Ely.
  Fact 0.1: The Diocese of Ely is a Church of England diocese.
  Fact 0.2: The Diocese of Ely is in the Province of Canterbury.
Sentence 1:  Conway became Bishop of Ely in 2010, translated from the Diocese of Salisbury where he was Bishop suffragan of Ramsbury.
  Fact 1.0: Conway became Bishop of Ely in 2010.
  Fact 1.1: Conway was translated to Bishop of Ely from the Diocese of Salisbury.
  Fact 1.2: Conway was Bishop suffragan of Ramsbury before becoming Bishop of Ely.
  Fact 1.3: Conway was Bishop suffragan of Ramsbury in the Diocese of Salisbury.
Sentence 2: The Diocese of Salisbury is a Church of England diocese in the south of England, within the ecclesiastical Province of Canterbury.
  Fact 2.0: The Diocese of Salisbury is a Church of England diocese.
  Fact 2.1: The Diocese of Salisbury is in the south of England.
  Fact 2.2: The Diocese of Salisbury is within the ecclesiastical Province of Canterbury.

Retrieved items:
<item 1>
Roman Catholic Archdiocese of Cashel and Emly
The Archdiocese of Cashel and Emly (Irish: "Ard-Deoise Chaisil agus Imligh" ) is a Roman Catholic archdiocese in mid-western Ireland.

 The archdiocese is led by the Archbishop of Cashel and Emly, who serves as pastor of the mother church, the Cathedral of the Assumption and metropolitan of the
ecclesiastical province of Cashel and Emly.

 The Diocese of Cashel was established in 1111 by the Synod of Rathbreasail.

 The ecclesiastical province, which was roughly co-extensive with the secular province of Munster, was created in 1152 by the Synod of Kells.

 The cathedral church of the archdiocese is located in Thurles, County Tipperary.

 The incumbent archbishop is Kieran O'Reilly.
</item 1>

<item 2>
Diocese of Salisbury
The Diocese of Salisbury is a Church of England diocese in the south of England, within the ecclesiastical Province of Canterbury.

 The diocese covers most of Dorset (excepting the deaneries of Bournemouth and Christchurch, which fall within the Diocese of Winchester), and most of Wiltshire
(excepting a part in the north and Swindon).

 The diocese is led by the Bishop of Salisbury (Nick Holtam) and the diocesan synod.

 The bishop's seat is at Salisbury Cathedral.
</item 2>

<item 3>
Ecclesiastical province
An ecclesiastical province is a general term for one of the basic forms of jurisdiction in Christian Churches with traditional hierarchical structure, including
Western Christianity and Eastern Christianity.

 In general, ecclesiastical province is consisted of several dioceses (or eparchies), one of them being the archdiocese (or archeparchy), headed by metropolitan
bishop or archbishop who has ecclesiastical jurisdiction over all other bishops of the province.
</item 3>

<item 4>
Ecclesiastical Province of Ontario
The Ecclesiastical Province of Ontario is one of the Anglican Church of Canada's four ecclesiastical provinces.

 It was established in 1912 out of six dioceses of the Ecclesiastical Province of Canada located in the civil Province of Ontario, and the Diocese of Moosonee
from the Ecclesiastical Province of Rupert's Land.
</item 4>

<item 5>
Dean of Chelmsford
The Dean of Chelmsford is the head ("primus inter pares" – first among equals) and chair of the Cathedral Chapter, the governing body of Chelmsford Cathedral,
the Cathedral Church of St Mary the Virgin, St Peter and St Cedd.

 Before 2000 the post was designated as a provost, which was then the equivalent of a dean at most English cathedrals.

 The cathedral is the mother church of the Diocese of Chelmsford and seat of the Bishop of Chelmsford.

 The Dean of Chelmsford is also responsible for the Chapel of St Peter-on-the-Wall at Bradwell-on-Sea, founded by St Cedd, among the oldest church buildings in
regular use in England.
</item 5>

<item 6>
St Chad's College, Durham
St Chad's College is a recognised (independent) college of Durham University in England, founded in 1904 as an Anglican hall for the training of Church of
England clergy.

 The main part of the college is located on the Bailey, occupying nine historic buildings at the east end of Durham Cathedral.

 It neighbours Hatfield College to its north, while St John's College and St Cuthbert's Society are to its south.

 The college is named after St Chad of Mercia, a 7th-century bishop.
</item 6>

<item 7>
York Minster
The Cathedral and Metropolitical Church of Saint Peter in York, commonly known as York Minster, is the cathedral of York, England, and is one of the largest of
its kind in Northern Europe.

 The minster is the seat of the Archbishop of York, the second-highest office of the Church of England, and is the mother church for the Diocese of York and the
Province of York.

 It is run by a dean and chapter, under the Dean of York.

 The title "minster" is attributed to churches established in the Anglo-Saxon period as missionary teaching churches, and serves now as an honorific title.

 Services in the minster are sometimes regarded as on the High Church or Anglo-Catholic end of the Anglican continuum.
</item 7>

<item 8>
Minster (church)
Minster is an honorific title given to particular churches in England, most famously York Minster in York, Westminster in London and Southwell Minster in
Southwell.

 The term "minster" is first found in royal foundation charters of the 7th century.

 Although it corresponds to the Latin "monasterium" or monastery, it then designated any settlement of clergy living a communal life and endowed by charter with
the obligation of maintaining the daily office of prayer.

 Widespread in 10th-century Anglo-Saxon England, minsters declined in importance with the systematic introduction of parishes and parish churches from the 11th
century onwards.

 It continued as a title of dignity in later medieval England, for instances where a cathedral, monastery, collegiate church or parish church had originated
with an Anglo-Saxon foundation.

 Eventually a minster came to refer more generally to "any large or important church, especially a collegiate or cathedral church".

 In the 21st century, the Church of England has designated additional minsters by bestowing the status on existing parish churches.
</item 8>

<item 9>
Guildford Cathedral
The Cathedral Church of the Holy Spirit, Guildford is the Anglican cathedral at Guildford, Surrey, England.

 The Lord Onslow donated the land on which the Cathedral was built with a covenant for this purpose.

 Designed by Sir Edward Maufe and built between 1936 and 1961, it is the seat of the Diocese of Guildford.
</item 9>

<item 10>
Paul Burbridge
John Paul Burbridge was the Dean of Norwich in the latter part of the 20th century (1983-1995).

 Born on 21 May 1932, he was educated at The King's School, Canterbury and King's College, Cambridge, New College, Oxford, and Wells Theological College.

 After National Service with the Royal Artillery, he was ordained to a curacy at Eastbourne Parish Church in 1959.

 In 1962 he was appointed vicar choral and chamberlain at York Minster.

 He was appointed residentiary canon precentor at York Minster in 1966.

 In 1976 he was appointed Archdeacon of Richmond and canon residentiary at Ripon Cathedral, a post he held until his appointment as Dean of Norwich in 1983
(F.S.A).
</item 10>

<item 11>
Graph query row:
diocese: Diocese of Ely
ecclesiastical_province: Province of Canterbury
</item 11>

<item 12>
Dick Herrick
The Very Rev Richard William Herrick (3 December 1913 - 5 May 1981) was an eminent Anglican priest in the 20th century.

 He was educated at King Edward VI School Retford and Leeds University and was initially a civil servant.

 He was ordained after a period of study at the College of the Resurrection, Mirfield in 1940.

 he held curacies at Duston and Portsea, Portsmouth before being appointed Vicar of St Michael’s, Northampton in 1947, a post he held for a decade.

 He was then a Canon Residentiary of Chelmsford Cathedral until 1978 when he was appointed Provost of Chelmsford.

 He died in post.
</item 12>

<item 13>
Bishop of Ely
The Bishop of Ely is the ordinary of the Church of England Diocese of Ely in the Province of Canterbury.

 The diocese roughly covers the county of Cambridgeshire (with the exception of the Soke of Peterborough), together with a section of north-west Norfolk and has
its episcopal see in the City of Ely, Cambridgeshire, where the seat is located at the Cathedral Church of the Holy Trinity.

 The current bishop is Stephen Conway, who signs "+Stephen Elien:" (abbreviation of the Latin adjective "Eliensis", meaning "of Ely").

 The diocesan bishops now reside in Bishop's House, Ely, the former cathedral deanery.

 Conway became Bishop of Ely in 2010, translated from the Diocese of Salisbury where he was Bishop suffragan of Ramsbury.
</item 13>

<item 14>
St Chad's Cathedral, Birmingham
The Metropolitan Cathedral Church and Basilica of Saint Chad is the mother church of the Archdiocese of Birmingham and province of the Catholic Church in Great
Britain and is dedicated to Saint Chad of Mercia.

 Built by Augustus Welby Pugin and substantially complete by 1841, St Chad's is one of the first four Catholic churches that were constructed after the English
Reformation and raised to cathedral status in 1852.

 It is one of only four minor basilicas in England (the others being Downside Abbey, the National Shrine of Our Lady at Walsingham and Corpus Christi Priory,
this last now disused).

 St Chad's is a Grade II* listed building.

 The cathedral is located in a public greenspace near St Chad's Queensway, in central Birmingham.

 s of 2014 the Archbishop was Bernard Longley and the Dean Canon Gerry Breen.
</item 14>

<item 15>
Michael Yorke
Michael Leslie Yorke was an Anglican priest in the last decades of the 20th century and the first years of the 21st.

 He was born on 25 March 1939 and educated at Midhurst Grammar School and Magdalene College, Cambridge.

 Ordained in 1965 his first post was a curacy at Croydon Parish Church after which he served as Succentor, Precentor and Chaplain at Chelmsford Cathedral.

 Following this he was Rector of Hadstock, a Canon Residentiary at Chelmsford Cathedral, Vicar of St Margaret’s with St Nicholas, King’s Lynn and Provost of
Portsmouth Cathedral.

 In 1999 he became Dean of Lichfield, and is now in retirement as Dean Emeritus.
</item 15>

<item 16>
Roman Catholic Ecclesiastical Province of Miami
The Ecclesiastical Province of Miami is a Catholic ecclesiastical province covering the U.S. state of Florida.

 Its metropolitan bishop is the Archbishop of Miami, head of the Archdiocese of Miami.

 The province additionally includes the suffragan dioceses of Orlando, Palm Beach, Pensacola-Tallahassee, St. Augustine, St. Petersburg, and Venice.
</item 16>

<item 17>
Ellis Gowing
Gowing was educated at Fort Street High School and the University of Sydney; and ordained in 1907.

 He began his career as a Curate at The Oaks, New South Wales, after which he served at Armidale Cathedral.

 Coming to England he was on the staff of St James the Less, Bethnal Green then domestic chaplain to the Bishop of Chelmsford from 1914 to 1917.

 He was vicar of Prittlewell from 1917 until his death; an honorary canon of Chelmsford Cathedral from 1921 to 1938 and Rural Dean of Canewdon from 1918 to
1938.

 He was given the Freedom of the County Borough of Southend-on-Sea in 1953.
</item 17>

<item 18>
Diocese of Guildford
The Diocese of Guildford is a Church of England diocese covering nine of the eleven districts in Surrey, much of north-east Hampshire and a parish in Greater
London.

 The cathedral is Guildford Cathedral and the bishop is the Bishop of Guildford.

 Of the two provinces of the church it falls within the Province of Canterbury.
</item 18>

<item 19>
Dean of Guildford
The Dean of Guildford is the head ("primus inter pares" – first among equals) and chair of the chapter of canons, the ruling body of Guildford Cathedral.

 The dean and chapter are based at the "Cathedral Church of the Holy Spirit" in Guildford.

 The cathedral is the mother church of the Diocese of Guildford and seat of the Bishop of Guildford.

 The current dean is Dianna Gwilliams, who was installed on 15 September 2013.
</item 19>

<item 20>
Ecclesiastical Province of Freiburg
The Ecclesiastical Province of Freiburg ("Kirchenprovinz Freiburg") or Upper Rhenish Ecclesiastical Province ("Oberrheinische Kirchenprovinz") is an
ecclesiastical province of the Roman Catholic Church in the Upper Rhine area of Germany, centring on Freiburg im Breisgau.

 It covers the Roman Catholic Archdiocese of Freiburg, the Roman Catholic Diocese of Mainz and the Roman Catholic Diocese of Rottenburg-Stuttgart, covering
large areas of Baden-Württemberg and Hesse and small parts of Rhineland-Palatinate.

 Its metropolitan bishop is the Archbishop of Freiburg - that Archdiocese and the Province were both set up in 1821 in the wake of the 1801 Concordat and the
1815 Congress of Vienna.
</item 20>
=== END ITEM id=c6f67b283ca8d3d7 ===

=== ITEM id=f4005739188d1039 ===
Gold sentences and facts:
Sentence 0: In probability theory , two events are independent , statistically independent , or stochastically independent if the occurrence of one does not affect the probability of occurrence of the other . Similarly , two random variables are independent if the realization of one does not affect the probability distribution of the other .
  Fact 0.0: In probability theory, two events can be called independent.
  Fact 0.1: In probability theory, two events can be called statistically independent.
  Fact 0.2: In probability theory, two events can be called stochastically independent.
  Fact 0.3: Two events are independent if the occurrence of one does not affect the probability of occurrence of the other.
  Fact 0.4: Two random variables are independent if the realization of one does not affect the probability distribution of the other.

Retrieved items:
<item 1>
Independence (probability theory)
Drawing cards ( edit ) If two cards are drawn with replacement from a deck of cards , the event of drawing a red card on the first trial and that of drawing a
red card on the second trial are independent . By contrast , if two cards are drawn without replacement from a deck of cards , the event of drawing a red card
on the first trial and that of drawing a red card on the second trial are not independent , because a deck that has had a red card removed has proportionately
fewer red cards . Pairwise and mutual independence ( edit ) Pairwise independent , but not mutually independent , events . Mutually independent events .
Consider the two probability spaces shown . In both cases , P ( A ) = P ( B ) = 1 / 2 and P ( C ) = 1 / 4 .
</item 1>

<item 2>
Independence (probability theory)
Why this defines independence is made clear by rewriting with conditional probabilities : P ( A ∩ B ) = P ( A ) P ( B ) ⇔ P ( A ) = P ( A ∩ B ) P ( B ) = P ( A
∣ B ) ( \ displaystyle \ mathrm ( P ) ( A \ cap B ) = \ mathrm ( P ) ( A ) \ mathrm ( P ) ( B ) \ Leftrightarrow \ mathrm ( P ) ( A ) = ( \ frac ( \ mathrm ( P
) ( A \ cap B ) ) ( \ mathrm ( P ) ( B ) ) ) = \ mathrm ( P ) ( A \ mid B ) ) . and similarly P ( A ∩ B ) = P ( A ) P ( B ) ⇔ P ( B ) = P ( B ∣ A ) ( \
displaystyle \ mathrm ( P ) ( A \ cap B ) = \ mathrm ( P ) ( A ) \ mathrm ( P ) ( B ) \ Leftrightarrow \ mathrm ( P ) ( B ) = \ mathrm ( P ) ( B \ mid A ) ) .
</item 2>

<item 3>
Independence (probability theory)
16 ) ) + ( \ frac ( 1 ) ( 16 ) ) ) ) = ( \ tfrac ( 1 ) ( 2 ) ) = \ mathrm ( P ) ( B ) ) P ( C A B ) = 1 16 1 16 + 3 16 = 1 4 = P ( C ) ( \ displaystyle \ mathrm
( P ) ( C AB ) = ( \ frac ( \ frac ( 1 ) ( 16 ) ) ( ( \ frac ( 1 ) ( 16 ) ) + ( \ frac ( 3 ) ( 16 ) ) ) ) = ( \ tfrac ( 1 ) ( 4 ) ) = \ mathrm ( P ) ( C ) )
Mutual independence ( edit ) It is possible to create a three - event example in which P ( A ∩ B ∩ C ) = P ( A ) P ( B ) P ( C ) , ( \ displaystyle \ mathrm ( P
) ( A \ cap B \ cap C ) = \ mathrm ( P ) ( A ) \ mathrm ( P ) ( B ) \ mathrm ( P ) ( C ) ,
</item 3>

<item 4>
Independence means one event’s occurrence does not change another’s probability: \(P(A\cap B)=P(A)P(B)\). For random variables, their joint distribution factors
into their marginal distributions. With multiple events or variables, pairwise independence does not necessarily imply mutual independence; mutual independence
requires the product rule for every subset. Conditional independence means variables are independent once another variable is known. Independent variables have
zero covariance, but zero covariance alone does not imply independence. Examples: separate die rolls are independent
</item 4>

<item 5>
Independence (probability theory)
A ( \ displaystyle ( \ mathcal ( A ) ) ) and B ( \ displaystyle ( \ mathcal ( B ) ) ) are said to be independent if , whenever A ∈ A ( \ displaystyle A \ in ( \
mathcal ( A ) ) ) and B ∈ B ( \ displaystyle B \ in ( \ mathcal ( B ) ) ) , P ( A ∩ B ) = P ( A ) P ( B ) . ( \ displaystyle \ mathrm ( P ) ( A \ cap B ) = \
mathrm ( P ) ( A ) \ mathrm ( P ) ( B ) . )
</item 5>

<item 6>
Independence (probability theory)
) and yet no two of the three events are pairwise independent ( and hence the set of events are not mutually independent ) . This example shows that mutual
independence involves requirements on the products of probabilities of all combinations of events , not just the single events as in this example . See also (
edit ) Copula ( statistics ) Independent and identically distributed random variables Mutually exclusive events Subindependence Linear dependence between random
variables Conditional independence Normally distributed and uncorrelated does not imply independent Mean dependence References ( edit ) Jump up ^ Russell ,
Stuart ; Norvig , Peter ( 2002 ) . Artificial Intelligence : A Modern Approach . Prentice Hall . p. 478 . ISBN 0 - 13 - 790395 - 2 . ^ Jump up to : Feller , W (
1971 ) . `` Stochastic Independence '' . An Introduction to Probability Theory and Its Applications . Wiley . Jump up ^ George , Glyn , `` Testing for the
independence of three events , '' Mathematical Gazette 88 , November 2004 , 568 .
</item 6>

<item 7>
Independence (probability theory)
Using this definition , it is easy to show that if X and Y are random variables and Y is constant , then X and Y are independent , since the σ - algebra
generated by a constant random variable is the trivial σ - algebra ( ∅ , Ω ) . Probability zero events can not affect independence so independence also holds if
Y is only Pr - almost surely constant . Properties ( edit ) Self - independence ( edit ) Note that an event is independent of itself if and only if P ( A ) = P
( A ∩ A ) = P ( A ) ⋅ P ( A ) ⇔ P ( A ) = 0 or 1 ( \ displaystyle \ mathrm ( P ) ( A ) = \ mathrm ( P ) ( A \ cap A ) = \ mathrm ( P ) ( A ) \ cdot \ mathrm ( P
) ( A ) \ Leftrightarrow \ mathrm ( P ) ( A ) = 0 ( \ text ( or ) ) 1 ) . Thus an event is independent of itself if and only if it almost surely occurs or its
complement almost surely occurs .
</item 7>

<item 8>
Independence (probability theory)
The random variables in the first space are pairwise independent because P ( A B ) = P ( A C ) = 1 / 2 = P ( A ) , P ( B A ) = P ( B C ) = 1 / 2 = P ( B ) , and
P ( C A ) = P ( C B ) = 1 / 4 = P ( C ) ; but the three random variables are not mutually independent . The random variables in the second space are both
pairwise independent and mutually independent . To illustrate the difference , consider conditioning on two events . In the pairwise independent case , although
any one event is independent of each of the other two individually , it is not independent of the intersection of the other two : P ( A B C ) = 4 40 4 40 + 1 40
= 4 5 ≠ P ( A ) ( \ displaystyle \ mathrm ( P ) ( A BC ) = ( \ frac ( \ frac ( 4 ) ( 40 ) ) ( ( \ frac ( 4 ) ( 40 ) ) + ( \ frac ( 1 ) ( 40 ) ) ) ) = ( \ tfrac
( 4 )
</item 8>

<item 9>
Independence (probability theory)
frac ( 6 ) ( 40 ) ) ) ) = ( \ tfrac ( 2 ) ( 5 ) ) \ neq \ mathrm ( P ) ( C ) ) In the mutually independent case , however , P ( A B C ) = 1 16 1 16 + 1 16 = 1 2
= P ( A ) ( \ displaystyle \ mathrm ( P ) ( A BC ) = ( \ frac ( \ frac ( 1 ) ( 16 ) ) ( ( \ frac ( 1 ) ( 16 ) ) + ( \ frac ( 1 ) ( 16 ) ) ) ) = ( \ tfrac ( 1 )
( 2 ) ) = \ mathrm ( P ) ( A ) ) P ( B A C ) = 1 16 1 16 + 1 16 = 1 2 = P ( B ) ( \ displaystyle \ mathrm ( P ) ( B AC ) = ( \ frac ( \ frac ( 1 ) ( 16 ) ) ( (
\ frac ( 1 ) ( 16 ) ) + ( \ frac ( 1 ) ( 16 ) ) ) ) =
</item 9>

<item 10>
Independence (probability theory)
On the other hand , if the random variables are continuous and have a joint probability density function p , then X and Y are conditionally independent given Z
if p X Y Z ( x , y z ) = p X Z ( x z ) ⋅ p Y Z ( y z ) ( \ displaystyle p_ ( XY Z ) ( x , y z ) = p_ ( X Z ) ( x z ) \ cdot p_ ( Y Z ) ( y z ) ) for all real
numbers x , y and z such that p ( z ) > 0 . If discrete X and Y are conditionally independent given Z , then P ( X = x Y = y , Z = z ) = P ( X = x Z = z ) ( \
displaystyle \ mathrm ( P ) ( X = x Y = y , Z = z ) = \ mathrm ( P ) ( X = x Z = z ) ) for any x , y and z with P ( Z = z ) > 0 . That is , the conditional
distribution for X given Y and Z is the same as that given Z alone .
</item 10>

<item 11>
Independence (probability theory)
A finite set of events is mutually independent if every event is independent of any intersection of the other events -- that is , if and only if for every k -
element subset of ( A i ) i = 1 n ( \ displaystyle \ ( A_ ( i ) \ ) _ ( i = 1 ) ^ ( n ) ) , P ( ⋂ i = 1 k A i ) = ∏ i = 1 k P ( A i ) . ( \ displaystyle \
mathrm ( P ) \ left ( \ bigcap _ ( i = 1 ) ^ ( k ) A_ ( i ) \ right ) = \ prod _ ( i = 1 ) ^ ( k ) \ mathrm ( P ) ( A_ ( i ) ) . ) This is called the
multiplication rule for independent events . Note that it is not a single condition involving only the product of all the probabilities of all single events (
see below for a counterexample ) ; it must hold true for all subsets of events .
</item 11>

<item 12>
Independence (probability theory)
The new definition relates to the previous ones very directly : Two events are independent ( in the old sense ) if and only if the σ - algebras that they
generate are independent ( in the new sense ) . The σ - algebra generated by an event E ∈ Σ ( \ displaystyle E \ in \ Sigma ) is , by definition , σ ( ( E ) ) =
( ∅ , E , Ω ∖ E , Ω ) . ( \ displaystyle \ sigma ( \ ( E \ ) ) = \ ( \ emptyset , E , \ Omega \ setminus E , \ Omega \ ) . ) Two random variables X and Y
defined over Ω are independent ( in the old sense ) if and only if the σ - algebras that they generate are independent ( in the new sense ) . The σ - algebra
generated by a random variable X taking values in some measurable space S consists , by definition , of all subsets of Ω of the form X ( U ) , where U is any
measurable subset of S .
</item 12>

<item 13>
Independence (probability theory)
More than two random variables ( edit ) A set of random variables is pairwise independent if and only if every pair of random variables is independent . Even if
the set of random variables is pairwise independent , it is not necessarily mutually independent as defined next . A set of random variables is mutually
independent if and only if for any finite subset X 1 , ... , X n ( \ displaystyle X_ ( 1 ) , \ ldots , X_ ( n ) ) and any finite sequence of numbers a 1 , ... ,
a n ( \ displaystyle a_ ( 1 ) , \ ldots , a_ ( n ) ) , the events ( X 1 ≤ a 1 ) , ... , ( X n ≤ a n ) ( \ displaystyle \ ( X_ ( 1 ) \ leq a_ ( 1 ) \ ) , \ ldots
, \ ( X_ ( n ) \ leq a_ ( n ) \ ) ) are mutually independent events ( as defined above ) . The measure - theoretically inclined may prefer to substitute events
( X ∈ A ) for events ( X ≤ a ) in the above definition , where A is any Borel set .
</item 13>

<item 14>
Independence (probability theory)
1 Two random variables 1.2. 2 More than two random variables 1.2. 3 Conditional independence 1.3 Independent σ - algebras 2 Properties 2.1 Self - independence
2.2 Expectation and covariance 2.3 Characteristic function 3 Examples 3.1 Rolling dice 3.2 Drawing cards 3.3 Pairwise and mutual independence 3.4 Mutual
independence 4 See also 5 References Definition ( edit ) For events ( edit ) Two events ( edit ) Two events A and B are independent ( often written as A ⊥ B ( \
displaystyle A \ perp B ) or A ⊥ ⊥ B ( \ displaystyle A \ perp \ ! \ ! \ ! \ perp B ) ) if their joint probability equals the product of their probabilities : P
( A ∩ B ) = P ( A ) P ( B ) ( \ displaystyle \ mathrm ( P ) ( A \ cap B ) = \ mathrm ( P ) ( A ) \ mathrm ( P ) ( B ) ) .
</item 14>

<item 15>
Independence (probability theory)
The formal definition of conditional independence is based on the idea of conditional distributions . If X , Y , and Z are discrete random variables , then we
define X and Y to be conditionally independent given Z if P ( X ≤ x , Y ≤ y Z = z ) = P ( X ≤ x Z = z ) ⋅ P ( Y ≤ y Z = z ) ( \ displaystyle \ mathrm ( P ) ( X
\ leq x , Y \ leq y \ ; \ ; Z = z ) = \ mathrm ( P ) ( X \ leq x \ ; \ ; Z = z ) \ cdot \ mathrm ( P ) ( Y \ leq y \ ; \ ; Z = z ) ) for all x , y and z such
that P ( Z = z ) > 0 .
</item 15>

<item 16>
Independence (probability theory)
That is , X and Y with cumulative distribution functions F X ( x ) ( \ displaystyle F_ ( X ) ( x ) ) and F Y ( y ) ( \ displaystyle F_ ( Y ) ( y ) ) , and
probability densities f X ( x ) ( \ displaystyle f_ ( X ) ( x ) ) and f Y ( y ) ( \ displaystyle f_ ( Y ) ( y ) ) , are independent iff the combined random
variable ( X , Y ) has a joint cumulative distribution function F X , Y ( x , y ) = F X ( x ) F Y ( y ) , ( \ displaystyle F_ ( X , Y ) ( x , y ) = F_ ( X ) ( x
) F_ ( Y ) ( y ) , ) or equivalently , if the joint density exists , f X , Y ( x , y ) = f X ( x ) f Y ( y ) . ( \ displaystyle f_ ( X , Y ) ( x , y ) = f_ ( X
) ( x ) f_ ( Y ) ( y ) . )
</item 16>

<item 17>
Independence (probability theory)
Thus , the occurrence of B does not affect the probability of A , and vice versa . Although the derived expressions may seem more intuitive , they are not the
preferred definition , as the conditional probabilities may be undefined if P ( A ) or P ( B ) are 0 . Furthermore , the preferred definition makes clear by
symmetry that when A is independent of B , B is also independent of A . More than two events ( edit ) A finite set of events ( A i ) i = 1 n ( \ displaystyle \
( A_ ( i ) \ ) _ ( i = 1 ) ^ ( n ) ) is pairwise independent if every pair of events is independent -- that is , if and only if for all distinct pairs of
indices m , k , P ( A m ∩ A k ) = P ( A m ) P ( A k ) . ( \ displaystyle \ mathrm ( P ) ( A_ ( m ) \ cap A_ ( k ) ) = \ mathrm ( P ) ( A_ ( m ) ) \ mathrm ( P )
( A_ ( k ) ) . )
</item 17>

<item 18>
Independence (probability theory)
Independence ( probability theory ) - wikipedia Independence ( probability theory ) Jump to : navigation , search Part of a series on Statistics Probability
theory Probability axioms Probability space Sample space Elementary event Event Random variable Probability measure Complementary event Joint probability
Marginal probability Conditional probability Independence Conditional independence Law of total probability Law of large numbers Bayes ' theorem Boole 's
inequality Venn diagram Tree diagram In probability theory , two events are independent , statistically independent , or stochastically independent if the
occurrence of one does not affect the probability of occurrence of the other . Similarly , two random variables are independent if the realization of one does
not affect the probability distribution of the other . The concept of independence extends to dealing with collections of more than two events or random
variables , in which case the events are pairwise independent if each pair are independent of each other , and the events are mutually independent if each event
is independent of each other combination of events . Contents ( hide ) 1 Definition 1.1 For events 1.1. 1 Two events 1.1. 2 More than two events 1.2 For random
variables 1.2. 1 Two random variables 1.2.
</item 18>

<item 19>
Independence (probability theory)
( \ displaystyle \ varphi _ ( ( X , Y ) ) ( t , s ) = \ varphi _ ( X ) ( t ) \ cdot \ varphi _ ( Y ) ( s ) . ) In particular the characteristic function of
their sum is the product of their marginal characteristic functions : φ X + Y ( t ) = φ X ( t ) ⋅ φ Y ( t ) , ( \ displaystyle \ varphi _ ( X + Y ) ( t ) = \
varphi _ ( X ) ( t ) \ cdot \ varphi _ ( Y ) ( t ) , ) though the reverse implication is not true . Random variables that satisfy the latter condition are
called subindependent . Examples ( edit ) Rolling dice ( edit ) The event of getting a 6 the first time a die is rolled and the event of getting a 6 the second
time are independent . By contrast , the event of getting a 6 the first time a die is rolled and the event that the sum of the numbers seen on the first and
second trials is 8 are not independent .
</item 19>

<item 20>
Independence (probability theory)
For more than two events , a mutually independent set of events is ( by definition ) pairwise independent ; but the converse is not necessarily true ( see below
for a counterexample ) . For random variables ( edit ) Two random variables ( edit ) Two random variables X and Y are independent if and only if ( iff ) the
elements of the π - system generated by them are independent ; that is to say , for every a and b , the events ( X ≤ a ) and ( Y ≤ b ) are independent events (
as defined above ) .
</item 20>
=== END ITEM id=f4005739188d1039 ===
