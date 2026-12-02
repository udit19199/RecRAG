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

=== ITEM id=93bca4735e5f52f3 ===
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
List of North American cities by population
300 2015 48 San Luis Potosí Mexico 759,854 2015 49 Veracruz Mexico 752,171 2015 50 San Pedro Sula Honduras 742,118 2015 51 Santiago de los Caballeros Dominican
Republic 723,162 2015 52 Culiacán Mexico 720,798 2015 53 Winnipeg Canada 718,400 2015 54 Mexicali Mexico 717,628 2015 55 Cancún Mexico 711,682 2015 56 Acapulco
Mexico 710,261 2015 57 Tlalnepantla Mexico 700,734 2015 58 Seattle United States 684,451 2015 59 Guadalupe Mexico 682,880 2015 60 Denver United States 682,545
2015 61 El Paso United States 681,124 2015 62 Chimalhuacán Mexico 679,811 2015 63 Detroit United States 677,116 2015 64 Washington , D.C. United States 672,228
2015 65 Kingston Jamaica 669,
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
Beijing
1974 : Tehran 1978 : Bangkok 1982 : Delhi 1986 : Seoul 1990 : Beijing 1994 : Hiroshima 1998 : Bangkok 2002 : Busan 2006 : Doha 2010 : Guangzhou 2014 : Incheon
2018 : Jakarta / Palembang 2022 : Hangzhou Winter 1986 : Sapporo 1990 : Sapporo 1996 : Harbin 1999 : Kangwon 2003 : Aomori 2007 : Changchun 2011 : Astana -
Almaty 2017 : Sapporo Host cities of the IAAF World Championships in Athletics 1983 : Helsinki 1987 : Rome 1991 : Tokyo 1993 : Stuttgart 1995 : Gothenburg 1997
: Athens 1999 : Seville 2001 : Edmonton 2003 : Saint - Denis 2005 : Helsinki 2007 : Osaka 2009 : Berlin 2011 : Daegu 2013 : Moscow 2015 : Beijing 2017 : London
2019 : Doha 2021 : Eugene World 's twenty most populous metropolitan areas 1 Tokyo -
</item 3>

<item 4>
List of North American cities by population
List of North American cities by Population - wikipedia List of North American cities by Population Jump to : navigation , search For the majority of cities in
North America , the most recent official population census results , estimates or short - term projections date to 2015 . This list compiles figures for all
North American cities with a population within city limits exceeding 500,000 that year . These figures do not reflect the population of the urban agglomeration
or metropolitan area which typically do not coincide with the administrative boundaries of the city . They refer to mid-2015 populations with the following
exceptions : Mexican cities , whose figures derive from the 2015 Intercensal Survey conducted by INEGI with a reference date of 15 March 2015 ; Calgary , whose
2015 municipal census had a reference date of April 1 ; Edmonton , which conducted municipal censuses in April 2014 and April 2016 but has not reported an
intercensal estimate of its 2015 population . The April 2016 census result is given instead .
</item 4>

<item 5>
List of North American cities by population
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 5>

<item 6>
Beijing
Western Coast Guanzhong Mid-Southern Liaoning Shandong Peninsula Yangtze River Mid-Reaches ( Yangtze River Valley ) Major Cities National Central Cities Beijing
Chongqing Guangzhou Shanghai Tianjin Special Administrative Regions Hong Kong Macau Regional Central Cities Chengdu Nanjing Shenyang Shenzhen Wuhan Xi'an
Sub-provincial cities Changchun Chengdu Dalian Guangzhou Hangzhou Harbin Jinan Nanjing Ningbo Qingdao Shenyang Shenzhen Wuhan Xi'an Xiamen Provincial capitals (
Prefecture - level ) Changsha Fuzhou Guiyang Haikou Hefei Kunming Lanzhou Nanchang Shijiazhuang Taiyuan Xining Zhengzhou Taibei Autonomous regional capitals
Hohhot Lhasa Nanning Ürümqi Yinchuan Comparatively large cities Anshan Baotou Benxi Datong Fushun Handan Huainan Jilin Luoyang Suzhou Tangshan Qiqihar Wuxi
Xuzhou Zibo Prefecture - level cities by Province Hebei Shijiazhuang * Tangshan * Qinhuangdao Handan * Xingtai Baoding Zhangjiakou Chengde Cangzhou Langfang
</item 6>

<item 7>
List of North American cities by population
The City of Indianapolis comprises all of Marion County except the other incorporated municipalities within the county . See Indianapolis ( balance ) . Jump up
^ The administration of Veracruz is divided between the municipalities of Veracruz and Boca del Río . The population estimates of the two municipalities have
been combined . Jump up ^ Nashville is a consolidated city - county . The population given is for the entire city - county , excluding other incorporated places
lying within the city - county limits . See Nashville - Davidson ( balance ) , Tennessee . Jump up ^ The City of Louisville , Kentucky , and Jefferson County ,
Kentucky , are separate entities with a single consolidated city -- county government . The City of Louisville comprises all of Jefferson County except the
other incorporated municipalities within the county . See Louisville / Jefferson County metro government ( balance ) , Kentucky . Jump up ^ Population estimate
is that of the Hamilton census division , which consists solely of the City of Hamilton . References ( edit ) ^ Jump up to : `` Encuesta Intercensal 2015 :
Presentación de resultados '' ( PDF ) . INEGI . p. 5 .
</item 7>

<item 8>
List of North American cities by population
Oficina Nacional de Estadísticas . Archived from the original ( PDF ) on 2016 - 04 - 29 . Retrieved 2016 - 04 - 24 . ^ Jump up to : Population des municipalités
du Québec , décret 2016 ( Report ) . Institut de la statistique du Québec. 2015 - 12 - 30 . Retrieved 2016 - 04 - 24 . ^ Jump up to : `` Mexico : Main cities ''
. GeoHive . Archived from the original on 2016 - 10 - 28 . Retrieved 2016 - 12 - 15 . Jump up ^ `` 2016 Civic Census Results '' ( PDF ) . City of Calgary .
Retrieved August 6 , 2016 . ^ Jump up to : `` El INE te cuenta : principales resultados del censo a nivel departamental y municipios '' . Instituto Nacional de
Estadística Honduras . Retrieved 2016 - 04 - 05 . Jump up ^ `` 7 .
</item 8>

<item 9>
List of North American cities by population
310 2015 30 Naucalpan Mexico 970,012 2015 31 Ottawa Canada 956,710 2015 32 Austin United States 931,830 2015 33 Edmonton Canada 899,447 2016 34 Mérida Mexico
892,363 2015 35 Querétaro Mexico 878,931 2015 36 Toluca Mexico 873,536 2015 37 Jacksonville United States 868,031 2015 38 Chihuahua Mexico 867,736 2015 39 San
Francisco United States 864,816 2015 40 Indianapolis United States 853,173 2015 41 Columbus United States 850,106 2015 42 Fort Worth United States 833,319 2015
43 Charlotte United States 827,097 2015 44 Hermosillo Mexico 819,999 2015 45 Saltillo Mexico 791,074 2015 46 Aguascalientes Mexico 785,942 2015 47 Mississauga
Canada 761,300 2015 48 San Luis Potosí Mexico 759,
</item 9>

<item 10>
List of North American cities by population
INEGI . p. 5 . Retrieved 2016 - 11 - 08 . ^ Jump up to : `` 2015 Municipal Affairs Population List '' ( PDF ) . Alberta Municipal Affairs . ISBN 978 - 1 - 4601
- 2630 - 1 . Retrieved July 17 , 2016 . ^ Jump up to : `` Encuesta Intercensal 2015 : Tabulados - descarga '' . INEGI . Archived from the original on 2016 - 11
- 13 . Retrieved 2016 - 11 - 08 . ^ Jump up to : Brinkhoff , Thomas . `` Mexico : Administrative Division '' . City Population . Retrieved 2016 - 11 - 08 . ^
Jump up to : `` Annual Estimates of the Resident Population for Incorporated Places of 50,000 or More , Ranked by July 1 , 2015 Population : April 1 , 2010 to
July 1 , 2015 '' . United States Census Bureau , Population Division . May 2016 .
</item 10>

<item 11>
List of cities in the Americas by year of foundation
1848 Rio Verde Goiás Brazil 1848 Sacramento California United States 1849 Provo Utah United States 1849 Manizales Caldas Colombia 1851 San Luis Colorado United
States 1851 Seattle Washington United States 1851 Jericó Antioquia Colombia 1852 Mossoró Rio Grande do Norte Brazil 1852 São José dos Pinhais Paraná Brazil 1852
Colón Colón Panama 1853 Olympia Washington United States 1854 Omaha Nebraska United States 1854 Anajatuba Maranhão Brazil 1854 Topeka Kansas United States 1855
Aracaju Sergipe Brazil 1856 Lincoln Nebraska United States Originally called Lancaster . 1856 O'Fallon Missouri United States 1856 Sioux Falls South Dakota
United States 1857 Boquim Sergipe Brazil 1858 Carson City Nevada United States 1858 Denver Colorado United States 1859 Yankton South Dakota United States 1860
Chico California United States 1863 Boise Idaho United States 1863 Wichita Kansas United States 1864 Casper Wyoming United States Originally called Platte
Bridge Station .
</item 11>

<item 12>
List of North American cities by population
The April 2016 census result is given instead . Contents ( hide ) 1 List 2 See also 3 Notes 4 References List ( edit ) City Image Country Population Year Mexico
City Mexico 8,918,653 2015 New York City United States 8,550,405 2015 Los Angeles United States 3,971,883 2015 Toronto Canada 2,826,498 2015 Chicago United
States 2,720,546 2015 6 Houston United States 2,296,224 2015 7 Havana Cuba 2,117,625 2015 8 Montreal Canada 1,753,034 2015 9 Ecatepec de Morelos Mexico
1,677,678 2015 10 Philadelphia United States 1,567,442 2015 11 Phoenix United States 1,563,025 2015 12 San Antonio United States 1,469,845 2015 13 Guadalajara
Mexico 1,460,148 2015 14 Puebla Mexico 1,437,939 2015 15 San Diego United States 1,394,
</item 12>

<item 13>
Public holidays in the United States
Public holidays in the United States States Alabama Alaska Arizona Arkansas California Colorado Connecticut Delaware Florida Georgia Hawaii Idaho Illinois
Indiana Iowa Kansas Kentucky Louisiana Maine Maryland Massachusetts Michigan Minnesota Mississippi Missouri Montana Nebraska Nevada New Hampshire New Jersey New
Mexico New York North Carolina North Dakota Ohio Oklahoma Oregon Pennsylvania Rhode Island South Carolina South Dakota Tennessee Texas Utah Vermont Virginia
Washington West Virginia Wisconsin Wyoming Federal district Washington , D.C. Insular areas American Samoa Guam Northern Mariana Islands Puerto Rico U.S. Virgin
Islands Life in the United States Crime Culture Economic issues affluence eviction home - ownership household income income inequality labor unions middle class
personal income poverty standard of living wealth Education ( attainment ) Family structure Health health care health insurance Holidays Homelessness Human
rights Languages Passenger vehicle transport Political ideologies Race Religion Social class Society Sports United States articles History By event Timeline of
U.S.
</item 13>

<item 14>
List of North American cities by population
Instituto Nacional de Estadistica Guatemala . Archived from the original ( PDF ) on 2015 - 04 - 04 . Retrieved 2015 - 06 - 03 . ^ Jump up to : POPULATION TOTALE
, DE 18 ANS ET PLUS MENAGES ET DENSITES ESTIMES EN 2015 ( PDF ) ( Report ) . Institut Haïtien de Statistique et d'Informatique ( IHSI ) . March 2015 . p. 23 .
Archived from the original ( PDF ) on 2015 - 11 - 06 . Retrieved 2016 - 05 - 01 . Jump up ^ `` Standard Geographical Classification ( SGC ) 2006 : Economic
Regions ( 3510 - Ottawa , census subdivisions ) '' . Statistics Canada . 2014 - 04 - 01 . Archived from the original on 2015 - 05 - 30 . Retrieved 2016 - 05 -
01 . ^ Jump up to : `` 2016 Municipal Census Results '' . City of Edmonton .
</item 14>

<item 15>
List of North American cities by population
437,939 2015 15 San Diego United States 1,394,928 2015 16 Juárez Mexico 1,382,753 2015 17 León Mexico 1,349,224 2015 18 Dallas United States 1,300,092 2015 19
Tijuana Mexico 1,298,475 2015 20 Calgary Canada 1,230,915 2015 21 Tegucigalpa Honduras 1,190,230 2015 22 Zapopan Mexico 1,179,681 2015 23 Monterrey Mexico
1,109,171 2015 24 Managua Nicaragua 1,048,134 2015 25 Nezahualcóyotl Mexico 1,039,867 2015 26 San Jose United States 1,026,908 2015 27 Santo Domingo Dominican
Republic 1,007,997 2015 28 Guatemala City Guatemala 994,078 2015 29 Port - au - Prince Haiti 987,310 2015 30 Naucalpan Mexico 970,
</item 15>

<item 16>
List of North American cities by population
C. United States 672,228 2015 65 Kingston Jamaica 669,627 2015 66 Boston United States 667,137 2015 67 Tlaquepaque Mexico 664,193 2015 68 Memphis United States
655,770 2015 69 Nashville United States 654,610 2015 70 Torreón Mexico 653,150 2015 71 Vancouver Canada 648,608 2015 72 Portland United States 632,309 2015 73
Reynosa Mexico 631,611 2015 74 Oklahoma City United States 631,346 2015 75 Las Vegas United States 623,747 2015 76 Baltimore United States 621,849 2015 77
Brampton Canada 620,700 2016 78 Louisville United States 615,366 2015 79 Morelia Mexico 608,190 2015 80 Milwaukee United States 600,155 2015 81 Tuxtla Gutiérrez
Mexico 598,710 2015 82 Apodaca Mexico 597,207 2015 83 Durango Mexico 590,
</item 16>

<item 17>
List of North American cities by population
^ Jump up to : Population estimate has a reference date of March 15 , 2015 . Jump up ^ Population estimate is that of the Toronto census division , which
consists solely of the City of Toronto . ^ Jump up to : Population estimate is that of the entire municipio . ^ Jump up to : Population estimate is that of the
cabecera municipal ( municipal seat ) . Jump up ^ Population from municipal census based on a census date of April 1 , 2015 . In April 2016 Calgary 's annual
municipal census reported a population of 1,235,171 . Jump up ^ The administration of Naucalpan is divided between the municipalities of Naucalpan and
Huixquilucan . The population projections for each portion of the city have been combined . Jump up ^ Population estimate is that of the Ottawa census division
, which consists solely of the City of Ottawa . Jump up ^ Population from municipal census based on a census date of April 1 , 2016 . Jump up ^ The City of
Indianapolis , Indiana , and Marion County , Indiana , are separate entities with a single consolidated city -- county government .
</item 17>

<item 18>
List of North American cities by population
Retrieved 2016 - 05 - 01 . ( hide ) World 's largest cities City proper World ( Capitals ) Americas ( North Latin Central South ) Asia ( Arab world ASEAN Arabia
Far East ) Europe ( European Union Nordic ) Metropolitan area World Americas ( North South West Indies ) Europe ( European Union Nordic ) Asia Africa
Transborder Aggregate urban area † World Europe ( European Union Nordic ) Asia Urban agglomeration † North America Europe ( European Union ) Asia Historical
World Europe Related articles Global city Megacity Megalopolis Conurbation Suburbs † Aggregate urban areas are entire continuous built - up areas , grouping
together contiguous cities ( known as conurbations ) , whereas urban agglomerations are the built - up areas of individual cities . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=List_of_North_American_cities_by_population&oldid=822737139 '' Categories : Lists of cities by population Lists of
cities in the Americas North America - related lists Cities in North America Talk Contents About Wikipedia Español اردو 中文 Edit links This page was last edited
on 28 January 2018 , at 05 : 43 .
</item 18>

<item 19>
Beijing
The Beijing Capital International Airport has been the second busiest in the world by passenger traffic since 2010 , and , as of 2016 , the city 's subway
network is the busiest and second longest in the world , after Shanghai 's subway system . The city 's history dates back three millennia . As the last of the
Four Great Ancient Capitals of China , Beijing has been the political center of the country for much of the past eight centuries . With mountains surrounding
the inland city on three sides , in addition to the old inner and outer city walls , Beijing was strategically poised and developed to be the residence of the
emperor and thus was the perfect location for the imperial capital . Beijing was the largest city in the world by population for much of the second millennium
A.D. The city is renowned for its opulent palaces , temples , parks , gardens , tombs , walls and gates . Its art treasures and universities have made it center
of culture and art in China . Encyclopædia Britannica notes that `` few cities in the world have served for so long as the political headquarters and cultural
centre of an area as immense as China . ''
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
=== END ITEM id=93bca4735e5f52f3 ===

=== ITEM id=3e325367b706a51f ===
Gold sentences and facts:
Sentence 0: The Great Gatsby is a 1925 novel written by American author F. Scott Fitzgerald that follows a cast of characters living in the fictional town of West Egg on prosperous Long Island in the summer of 1922 . The story primarily concerns the young and mysterious millionaire Jay Gatsby and his quixotic passion and obsession for the beautiful former debutante Daisy Buchanan . Considered to be Fitzgerald 's magnum opus , The Great Gatsby explores themes of decadence , idealism , resistance to change , social upheaval , and excess , creating a portrait of the Jazz Age or the Roaring Twenties that has been described as a cautionary tale regarding the American Dream .
  Fact 0.0: The Great Gatsby is a 1925 novel.
  Fact 0.1: The Great Gatsby was written by American author F. Scott Fitzgerald.
  Fact 0.2: The Great Gatsby follows a cast of characters living in the fictional town of West Egg on prosperous Long Island in the summer of 1922.
  Fact 0.3: The fictional town of West Egg is on prosperous Long Island.
  Fact 0.4: The story of The Great Gatsby primarily concerns the young and mysterious millionaire Jay Gatsby.
  Fact 0.5: The story of The Great Gatsby concerns Jay Gatsby's quixotic passion and obsession for the beautiful former debutante Daisy Buchanan.
  Fact 0.6: Daisy Buchanan is a beautiful former debutante.
  Fact 0.7: The Great Gatsby is considered to be Fitzgerald's magnum opus.
  Fact 0.8: The Great Gatsby explores themes of decadence, idealism, resistance to change, social upheaval, and excess.
  Fact 0.9: The Great Gatsby creates a portrait of the Jazz Age, also called the Roaring Twenties.
  Fact 0.10: The Great Gatsby has been described as a cautionary tale regarding the American Dream.
Sentence 1: Set on the prosperous Long Island of 1922 , The Great Gatsby provides a critical social history of America during the Roaring Twenties within its fictional narrative . That era , known for unprecedented economic prosperity , the evolution of jazz music flapper culture , new technologies in communication ( motion pictures , broadcast radio , recorded music ) forging a genuine mass culture ; and bootlegging , along with other criminal activity , is plausibly depicted in Fitzgerald 's novel . Fitzgerald uses many of these societal developments of the 1920s that were to build Gatsby 's stories from many of the simple details like automobiles to broader themes like Fitzgerald 's discreet allusions to the organized crime culture which was the source of Gatsby 's fortune . Fitzgerald depicts the garish society of the Roaring Twenties by placing the book 's plotline within the historical context of the era .
  Fact 1.0: The Great Gatsby is set on the prosperous Long Island of 1922.
  Fact 1.1: The Great Gatsby provides a critical social history of America during the Roaring Twenties within its fictional narrative.
  Fact 1.2: The Roaring Twenties era was known for unprecedented economic prosperity.
  Fact 1.3: The Roaring Twenties era was known for the evolution of jazz music and flapper culture.
  Fact 1.4: The Roaring Twenties era saw new technologies in communication: motion pictures, broadcast radio, and recorded music.
  Fact 1.5: The new communication technologies of the Roaring Twenties forged a genuine mass culture.
  Fact 1.6: The Roaring Twenties era saw bootlegging, along with other criminal activity.
  Fact 1.7: Bootlegging and other criminal activity of the Roaring Twenties are plausibly depicted in Fitzgerald's novel.
  Fact 1.8: Fitzgerald uses many societal developments of the 1920s to build the stories of Gatsby.
  Fact 1.9: Fitzgerald uses these societal developments in his novel, from simple details like automobiles to broader themes.
  Fact 1.10: Fitzgerald makes discreet allusions in his novel to the organized crime culture.
  Fact 1.11: The organized crime culture was the source of Gatsby's fortune.
  Fact 1.12: Fitzgerald depicts the garish society of the Roaring Twenties.
  Fact 1.13: Fitzgerald depicts the garish society by placing the book's plotline within the historical context of the era.

Retrieved items:
<item 1>
The Great Gatsby
Jump up ^ `` 100 Best Novels '' . Modern Library . Retrieved 14 May 2014 . ^ Jump up to : Bruccoli 2000 , pp. 53 -- 54 Jump up ^ Gross , Dalton ( 1998 ) .
Understanding the Great Gatsby : A Student Casebook to Issues , Sources , and Historical Documents . Westport , Connecticut : Greenwood Press . p. 167 . Jump up
^ Kellogg , Carolyn . `` Last gasp of the Gatsby house '' . Los Angeles Times . Retrieved 26 April 2013 . ^ Jump up to : SparkNotes Editors . `` The Great
Gatsby : Context '' . SparkNotes . Retrieved 2013 - 11 - 25 . CS1 maint : Extra text : authors list ( link ) Jump up ^ Powers , Thomas ( July 4 , 2013 ) . ``
The Road to West Egg '' . London Review of Books . 13 . pp. 9 -- 11 . Jump up ^ Sarah Churchwell ( June 17 , 2014 ) .
</item 1>

<item 2>
The Great Gatsby
Contents ( hide ) 1 Historical context 2 Plot summary 3 Major characters 4 Writing and production 5 Cover art 6 Title 7 Themes 8 Reception 9 Legacy and modern
analysis 10 Adaptations 10.1 Ballet 10.2 Computer games 10.3 Film and television 10.4 Literature 10.5 Opera 10.6 Radio 10.7 Theater 11 See also 12 Notes 13
References 13.1 Bibliography 14 External links Historical context ( edit ) Set on the prosperous Long Island of 1922 , The Great Gatsby provides a critical
social history of America during the Roaring Twenties within its fictional narrative . That era , known for unprecedented economic prosperity , the evolution of
jazz music flapper culture , new technologies in communication ( motion pictures , broadcast radio , recorded music ) forging a genuine mass culture ; and
bootlegging , along with other criminal activity , is plausibly depicted in Fitzgerald 's novel .
</item 2>

<item 3>
The Great Gatsby
Considered to be Fitzgerald 's magnum opus , The Great Gatsby explores themes of decadence , idealism , resistance to change , social upheaval , and excess ,
creating a portrait of the Jazz Age or the Roaring Twenties that has been described as a cautionary tale regarding the American Dream . Fitzgerald -- inspired
by the parties he had attended while visiting Long Island 's north shore -- began planning the novel in 1923 , desiring to produce , in his words , `` something
new -- something extraordinary and beautiful and simple and intricately patterned . '' Progress was slow , with Fitzgerald completing his first draft following
a move to the French Riviera in 1924 . His editor , Maxwell Perkins , felt the book was vague and persuaded the author to revise over the following winter .
Fitzgerald was repeatedly ambivalent about the book 's title and he considered a variety of alternatives , including titles that referenced the Roman character
Trimalchio ; the title he was last documented to have desired was Under the Red , White , and Blue .
</item 3>

<item 4>
The Great Gatsby
Although this passage has some resemblance to the painting , a closer explanation can be found in the description of Daisy Buchanan as the `` girl whose
disembodied face floated along the dark cornices and blinding signs . '' Ernest Hemingway wrote in A Moveable Feast that when Fitzgerald lent him a copy of The
Great Gatsby to read , he immediately disliked the cover , but `` Scott told me not to be put off by it , that it had to do with a billboard along a highway in
Long Island that was important in the story . He said he had liked the jacket and now he did n't like it . '' Title ( edit ) Fitzgerald had difficulty choosing
a title for his novel and entertained many choices before reluctantly choosing The Great Gatsby , a title inspired by Alain - Fournier 's Le Grand Meaulnes .
Prior , Fitzgerald shifted between Gatsby ; Among Ash - Heaps and Millionaires ; Trimalchio ; Trimalchio in West Egg ; On the Road to West Egg ; Under the Red ,
White , and Blue ; Gold - Hatted Gatsby ; and The High - Bouncing Lover .
</item 4>

<item 5>
The Great Gatsby
The New York Times . Jump up ^ Bruccoli 2000 , pp. 38 -- 39 Jump up ^ Bruccoli 2000 , p. 45 Jump up ^ Randall , Mónica ( 2003 ) . The Mansions of Long Island 's
Gold Coast . Rizzoli . pp. 275 -- 277 . ISBN 978 - 0 - 8478 - 2649 - 0 . Jump up ^ West , James L.W. , III ( 2000 ) . Trimalchio : An Early Version of The Great
Gatsby . The Cambridge Edition of the Works of F. Scott Fitzgerald . Cover Design by Dennis M. Arnold . Cambridge University Press . p. xi . ISBN 0 - 521 -
89047 - 0 . Retrieved 27 July 2013 . He produces 18,000 words ; most of this material is later discarded , but he salvages the short story `` Absolution , ''
published in June 1924 . Jump up ^ Haglund , David ( 7 May 2013 ) . `` The Forgotten Childhood of Jay Gatsby '' .
</item 5>

<item 6>
The Great Gatsby
p. 87 . ISBN 9781438108452 . He settled on The Great Gatsby in December 1924 , but in January and March 1925 he continued to express his concern to Perkins
about the title , cabling from CAPRI on March 19 : ' CRAZY ABOUT TITLE UNDER THE RED WHITE AND BLUE STOP WHART ( sic ) WOULD DELAY BE ' Jump up ^ Lipton ,
Gabrielle . `` Where Is Jay Gatsby 's Mansion ? '' . slate.com . The Slate Group , a Division of the Washington Post Company . Retrieved 6 May 2013 . However ,
nearing the time of publication , Fitzgerald , who despised the title The Great Gatsby and toiled for months to think of something else , wrote to Perkins that
he had finally found one : Under the Red , White , and Blue . Unfortunately , it was too late to change . Jump up ^ Churchwell , Sarah ( 3 May 2013 ) . `` What
makes The Great Gatsby great ? '' . The Guardian . Retrieved 11 October 2013 .
</item 6>

<item 7>
The Great Gatsby
`` What makes The Great Gatsby great ? '' . The Guardian . Retrieved 11 October 2013 . ^ Jump up to : Symkus , Ed ( 4 May 2013 ) . `` ' Gatsby ' : What 's so
great ? '' . Boston Globe . Retrieved 5 May 2013 . ^ Jump up to : Gillespie , Nick ( 2 May 2013 ) . `` The Great Gatsby 's Creative Destruction '' . Reason .
Retrieved 12 May 2013 . Jump up ^ Pearson , Roger L. `` Gatsby : False Prophet of the American Dream . '' The English Journal 59.5 ( 1970 ) : n . pag . JSTOR .
Web . 12 Apr. 2015 . Jump up ^ Leland , Person S. `` ' Herstory ' and Daisy Buchanan . '' American Literature , Vol. 50 , No. 2 , ( May , 1978 ) , pp. 250 --
257 . Web . ^ Jump up to : O'Meara , Lauraleigh ( 2002 ) .
</item 7>

<item 8>
The Great Gatsby
In this novel , Great Neck ( King 's Point ) became the `` new money '' peninsula of West Egg and Port Washington ( Sands Point ) the old - money East Egg .
Several mansions in the area served as inspiration for Gatsby 's home , such as Oheka Castle and Beacon Towers , since demolished . By mid-1923 , Fitzgerald had
written 18,000 words for his novel but discarded most of his new story as a false start , some of which resurfaced in the 1924 short story `` Absolution '' .
Work on The Great Gatsby began in earnest in April 1924 . Fitzgerald wrote in his ledger , `` Out of woods at last and starting novel . '' He decided to make a
departure from the writing process of his previous novels and told Perkins that the novel was to be a `` consciously artistic achievement '' and a `` purely
creative work -- not trashy imaginings as in my stories but the sustained imagination of a sincere and yet radiant world . '' He added later , during editing ,
that he felt `` an enormous power in me now , more than I 've ever had . ''
</item 8>

<item 9>
The Great Gatsby
In her book Careless People : Murder , Mayhem and the Invention of ' The Great Gatsby ( 2013 ) , Sarah Churchwell speculates that parts of the ending of The
Great Gatsby were based on the Hall - Mills Case . Based on her forensic search for clues , she asserts that the two victims in the Hall - Mills murder case
inspired the characters who were murdered in The Great Gatsby . Plot summary ( edit ) The main events of the novel take place in the summer of 1922 . Nick
Carraway , a Yale graduate and veteran of the Great War from the Midwest -- who serves as the novel 's narrator -- takes a job in New York as a bond salesman .
He rents a small house on Long Island , in the fictional village of West Egg , next door to the lavish mansion of Jay Gatsby , a mysterious multi-millionaire
who holds extravagant parties but does not participate in them . Nick drives around the bay to East Egg for dinner at the home of his cousin , Daisy Fay
Buchanan , and her husband , Tom , a college acquaintance of Nick 's .
</item 9>

<item 10>
The Great Gatsby
Soon after this burst of inspiration , work slowed while the Fitzgeralds made a move to the French Riviera , where a serious crisis in their relationship soon
developed . By August , however , Fitzgerald was hard at work and completed what he believed to be his final manuscript in October , sending the book to his
editor , Maxwell Perkins , and agent , Harold Ober , on October 30 . The Fitzgeralds then moved to Rome for the winter . Fitzgerald made revisions through the
winter after Perkins informed him in a November letter that the character of Gatsby was `` somewhat vague '' and Gatsby 's wealth and business , respectively ,
needed `` the suggestion of an explanation '' and should be `` adumbrated '' . Content after a few rounds of revision , Fitzgerald returned the final batch of
revised galleys in the middle of February 1925 . Fitzgerald 's revisions included an extensive rewriting of Chapter VI and VIII . Despite this , he refused an
offer of $10,000 for the serial rights in order not to delay the book 's publication . He had received a $3,939 advance in 1923 and $1,981.25 upon publication .
</item 10>

<item 11>
The Great Gatsby
From their brief meetings and casual encounters at that time , Gatsby became ( and still is ) deeply in love with Daisy . Even more , he became obsessed with
the idea of her , and the ideal of living in the world he saw her living in , as the fulfillment of all the possible dreams he could ever have . Jordan confides
in Nick that the only reason Gatsby bought the mansion is because it was across the bay from Tom and Daisy 's home , and that Gatsby 's extravagant lifestyle
and wild parties were an attempt to impress Daisy and raise her curiosity about her `` anonymous '' neighbor across the bay . Gatsby had hoped that one day
curiosity would have brought the unsuspecting Daisy to appear at his doorstep , and thereby he 'd be able to present himself as a `` new man '' , now of wealth
and position , and now able to join her at her side and within her world . That however never played out , and although Tom had been invited ( as a guest of
Jordan 's ) to a Gatsby party and had attended more than one of them , both he and Daisy had ( for different reasons ) never responded affirmatively to an RSVP
to attend as the Buchanans ( Mr.
</item 11>

<item 12>
The Great Gatsby
Jay Gatsby ( originally James `` Jimmy '' Gatz ) -- a young , mysterious millionaire with shady business connections ( later revealed to be a bootlegger ) ,
originally from North Dakota . He is obsessed with Daisy Buchanan , a beautiful debutante from Louisville , Kentucky whom he had met when he was a young
military officer stationed at the Army 's Camp Taylor in Louisville during World War I. Fitzgerald himself was actually based at Camp Taylor in Louisville when
he was in the Army and makes various references to Louisville in the novel , including the Seelbach Hotel where the Buchanan party stayed while in town for Tom
and Daisy 's wedding . The character is based on the bootlegger and former World War I officer , Max Gerlach , according to Some Sort of Epic Grandeur , Matthew
J. Bruccoli 's biography of F. Scott Fitzgerald . Gatsby is said to have briefly studied at Trinity College , Oxford in England after the end of World War I .
Daisy Fay Buchanan -- an attractive and effervescent , if shallow and self - absorbed , young Louisville , Kentucky debutante and socialite , identified as a
flapper .
</item 12>

<item 13>
The Great Gatsby
They introduce Nick to Jordan Baker , an attractive , cynical young golfer with whom Nick begins a romantic relationship . She reveals to Nick that Tom has a
mistress , Myrtle Wilson , who lives in the `` valley of ashes '' , an industrial dumping ground between West Egg and New York City . Not long after this
revelation , Nick travels to New York City with Tom and Myrtle to an apartment Tom keeps for his affairs with Myrtle and others . At Tom 's New York apartment ,
a vulgar and bizarre party takes place . It ends with Tom breaking Myrtle 's nose after she annoys him by saying Daisy 's name several times . The Plaza Hotel
in the early - 1920s As the summer progresses , Nick eventually receives an invitation to one of Gatsby 's parties . Nick encounters Jordan Baker at the party ,
and they meet Gatsby himself , an aloof and surprisingly young man who recognizes Nick from their same division in the Great War . Through Jordan , Nick later
learns that Gatsby knew Daisy through a purely chance meeting in 1917 , when Daisy and her friends were doing volunteer services ' work with young Officers
headed to Europe .
</item 13>

<item 14>
The Great Gatsby
The play failed miserably , and Fitzgerald worked that winter on magazine stories struggling to pay his debt caused by the production . The stories were , in
his words , `` all trash and it nearly broke my heart , '' although included among those stories was `` Winter Dreams '' , which Fitzgerald later described as
`` a sort of first draft of the Gatsby idea '' . After the birth of their child , the Fitzgeralds moved to Great Neck , New York , on Long Island , in October
1922 . The town was used as the scene of The Great Gatsby . Fitzgerald 's neighbors in Great Neck included such prominent and newly wealthy New Yorkers as
writer Ring Lardner , actor Lew Fields , and comedian Ed Wynn . These figures were all considered to be `` new money '' , unlike those who came from Manhasset
Neck or Cow Neck Peninsula , places which were home to many of New York 's wealthiest established families , and which sat across the bay from Great Neck . This
real - life juxtaposition gave Fitzgerald his idea for `` West Egg '' and `` East Egg '' .
</item 14>

<item 15>
The Great Gatsby
The Great Gatsby - Wikipedia The Great Gatsby Jump to : navigation , search This article is about the novel . For the film , TV and opera adaptations , see The
Great Gatsby ( disambiguation ) . The Great Gatsby Cover of the first edition in 1925 . Author F. Scott Fitzgerald Cover artist Francis Cugat Country United
States Language English Genre Novel Published April 10 , 1925 ( Charles Scribner 's Sons ) Media type Print ( hardcover & paperback ) Preceded by The Beautiful
and Damned ( 1922 ) Followed by Tender Is the Night ( 1934 ) The Great Gatsby is a 1925 novel written by American author F. Scott Fitzgerald that follows a cast
of characters living in the fictional town of West Egg on prosperous Long Island in the summer of 1922 . The story primarily concerns the young and mysterious
millionaire Jay Gatsby and his quixotic passion and obsession for the beautiful former debutante Daisy Buchanan .
</item 15>

<item 16>
The Great Gatsby
He forces the group to drive into New York City and confronts Gatsby in a suite at the Plaza Hotel , asserting that he and Daisy have a history that Gatsby
could never understand . In addition to that , he announces to his wife that Gatsby is a criminal whose fortune comes from bootlegging alcohol and other illegal
activities . Daisy realizes that her allegiance is to Tom , and Tom contemptuously sends her back to East Egg with Gatsby , attempting to prove that Gatsby can
not hurt her . When Nick , Jordan , and Tom drive through the valley of ashes on their way home , they discover that Gatsby 's car has struck and killed Tom 's
mistress , Myrtle . Nick later learns from Gatsby that Daisy , not Gatsby himself , was driving the car at the time of the accident but Gatsby took the blame .
Myrtle 's husband , George , falsely concludes that the driver of the yellow car is the secret lover he recently began suspecting she has , and sets out on foot
to find him . After finding out the yellow car is Gatsby 's , he arrives at Gatsby 's mansion where he fatally shoots Gatsby and then himself .
</item 16>

<item 17>
The Great Gatsby
Myrtle Wilson -- George 's wife , and Tom Buchanan 's mistress . Myrtle , who possesses a fierce vitality , is desperate to find refuge from her complacent
marriage , but unfortunately this leads to her tragic ending . She is accidentally killed by Gatsby 's car ( driven by Daisy , though Gatsby insists he would
take the blame for the accident ) . Meyer Wolfshiem -- a Jewish friend and mentor of Gatsby 's , described as a gambler who fixed the World Series . Wolfshiem
appears only twice in the novel , the second time refusing to attend Gatsby 's funeral . He is a clear allusion to Arnold Rothstein , a New York crime kingpin
who was notoriously blamed for the Black Sox Scandal which tainted the 1919 World Series . Writing and production ( edit ) The now - demolished Beacon Towers
served as an inspiration for Gatsby 's home Oheka Castle was another North Shore inspiration for the novel 's setting Fitzgerald began planning his third novel
in June 1922 , but it was interrupted by production of his play , The Vegetable , in the summer and fall .
</item 17>

<item 18>
The Great Gatsby
Nick stages an unsettlingly small funeral for Gatsby in which none of Gatsby 's associates or partygoers attend . Later , Nick runs into Tom in New York and
finds out that Tom had told George that Gatsby was Myrtle 's secret lover and that Gatsby had killed her , then gave Gatsby 's address to George . Nick breaks
up with Jordan , and , disillusioned with the East , moves back to the Midwest . Major characters ( edit ) Nick Carraway -- a Yale graduate originating from the
Midwest , a World War I veteran , and , at the start of the plot , a newly arrived resident of West Egg , who is aged 29 ( later 30 ) . He also serves as the
first - person narrator of the novel . He is Gatsby 's next - door neighbor and a bond salesman . He is easy - going , occasionally sarcastic , and somewhat
optimistic , although this latter quality fades as the novel progresses . He is a more grounded character than the others , and more practical , and is always
in awe of other character 's lifestyles and morals .
</item 18>

<item 19>
The Great Gatsby
The story deals with the limits and realities of America 's myths of social and class mobility ; and the inevitably hopeless lower class aspirations to rise
above the station ( s ) of their birth . The book in stark relief through the narrator , Nick Carraway , observes that : `` ... a sense of the fundamental
decencies is parcelled out unequally at birth . '' Using elements of irony and tragic ending , it also delves into themes of excesses of the rich , and
recklessness of youth . Others , like journalist Nick Gillespie , see The Great Gatsby as a story `` underlying permanence of class differences ; even in the
face of a modern economy 's attempt to assert that the class structure is based ; not on status and inherited position ; but , upon the innovation and the
ability of literally anyone , to succeed by meeting the ever - changing demands and tastes of consumers ' needs . ''
</item 19>

<item 20>
The Great Gatsby
Fitzgerald uses many of these societal developments of the 1920s that were to build Gatsby 's stories from many of the simple details like automobiles to
broader themes like Fitzgerald 's discreet allusions to the organized crime culture which was the source of Gatsby 's fortune . Fitzgerald depicts the garish
society of the Roaring Twenties by placing the book 's plotline within the historical context of the era . Fitzgerald 's visits to Long Island 's north shore
and his experience attending parties at mansions inspired The Great Gatsby 's setting . Today , there are a number of theories as to which mansion was the
inspiration for the book . One possibility is Land 's End , a notable Gold Coast Mansion where Fitzgerald may have attended a party . Many of the events in
Fitzgerald 's early life are reflected throughout The Great Gatsby . Fitzgerald was a young man from Minnesota , and like Nick , he was educated at an Ivy
League school , Princeton ( in Nick 's case , Yale ) .
</item 20>
=== END ITEM id=3e325367b706a51f ===

=== ITEM id=93185214091729a4 ===
Gold sentences and facts:
Sentence 0: The original start date was January 2002 , but was pushed to February 7 in Los Angeles , California . Locations included Burbank , Downey , New York City , LA / Ontario International Airport ( which doubled for Miami International Airport ) , Quebec City and Montreal . The film was shot in 147 locations in only 52 days . DiCaprio reflected , `` Scenes that we thought would take three days took an afternoon '' . Filming ran from April 25 -- 30 in Park Avenue , just outside the Waldorf - Astoria Hotel . Production moved to Orange , New Jersey and returned to Brooklyn for bank and courthouse scenes . Shooting also took place at the TWA Flight Center at John F. Kennedy International Airport . Quebec City was chosen for its European character and French feel . Place Royale , within Old Quebec , stands for Montrichard -- the church in the background of the arrest scene is Notre - Dame - des - Victoires . Filming ended on May 12 in Montreal .
  Fact 0.0: The original start date was January 2002.
  Fact 0.1: The start date was pushed to February 7 in Los Angeles, California.
  Fact 0.2: Locations included Burbank.
  Fact 0.3: Locations included Downey.
  Fact 0.4: Locations included New York City.
  Fact 0.5: Locations included LA / Ontario International Airport.
  Fact 0.6: LA / Ontario International Airport doubled for Miami International Airport.
  Fact 0.7: Locations included Quebec City.
  Fact 0.8: Locations included Montreal.
  Fact 0.9: The film was shot in 147 locations.
  Fact 0.10: The film was shot in only 52 days.
  Fact 0.11: DiCaprio reflected that scenes thought to take three days took an afternoon.
  Fact 0.12: Filming ran from April 25 to 30 in Park Avenue.
  Fact 0.13: Park Avenue filming was just outside the Waldorf-Astoria Hotel.
  Fact 0.14: Production moved to Orange, New Jersey.
  Fact 0.15: Production returned to Brooklyn for bank and courthouse scenes.
  Fact 0.16: Shooting also took place at the TWA Flight Center at John F. Kennedy International Airport.
  Fact 0.17: Quebec City was chosen for its European character.
  Fact 0.18: Quebec City was chosen for its French feel.
  Fact 0.19: Place Royale, within Old Quebec, stands for Montrichard.
  Fact 0.20: The church in the background of the arrest scene is Notre-Dame-des-Victoires.
  Fact 0.21: Filming ended on May 12 in Montreal.
Sentence 1: Catch Me If You Can is a 2002 American biographical crime film directed and co-produced by Steven Spielberg from a screenplay by Jeff Nathanson . The film is based on the life of Frank Abagnale , who , before his 19th birthday , successfully performed cons worth millions of dollars by posing as a Pan American World Airways pilot , a Georgia doctor and a Louisiana parish prosecutor . His primary crime was check fraud ; he became so experienced that the FBI eventually turned to him for help in catching other checking forgers . The film stars Leonardo DiCaprio and Tom Hanks , with Christopher Walken , Martin Sheen , and Nathalie Baye in supporting roles .
  Fact 1.0: Catch Me If You Can is a 2002 American biographical crime film.
  Fact 1.1: Catch Me If You Can was directed by Steven Spielberg.
  Fact 1.2: Catch Me If You Can was co-produced by Steven Spielberg.
  Fact 1.3: Catch Me If You Can has a screenplay by Jeff Nathanson.
  Fact 1.4: The film is based on the life of Frank Abagnale.
  Fact 1.5: Frank Abagnale successfully performed cons worth millions of dollars before his 19th birthday.
  Fact 1.6: Frank Abagnale performed cons by posing as a Pan American World Airways pilot.
  Fact 1.7: Frank Abagnale performed cons by posing as a Georgia doctor.
  Fact 1.8: Frank Abagnale performed cons by posing as a Louisiana parish prosecutor.
  Fact 1.9: Abagnale's primary crime was check fraud.
  Fact 1.10: Abagnale became so experienced that the FBI eventually turned to him for help.
  Fact 1.11: The FBI turned to Abagnale for help in catching other checking forgers.
  Fact 1.12: The film stars Leonardo DiCaprio.
  Fact 1.13: The film stars Tom Hanks.
  Fact 1.14: Christopher Walken, Martin Sheen, and Nathalie Baye have supporting roles in the film.
Sentence 2: Development for the film started in 1980 , but did not progress until 1997 , when the film rights to Abagnale 's book were sold to Spielberg 's DreamWorks . David Fincher , Gore Verbinski , Lasse Hallström , Miloš Forman , and Cameron Crowe had all been possible candidates for director before Spielberg decided to direct . Filming took place from February to May 2002 . The film was a financial and critical success , and was received positively by both critics and Abagnale .
  Fact 2.0: Development for the film started in 1980.
  Fact 2.1: Development did not progress until 1997.
  Fact 2.2: In 1997, the film rights to Abagnale's book were sold to Spielberg's DreamWorks.
  Fact 2.3: David Fincher was a possible candidate for director before Spielberg decided to direct.
  Fact 2.4: Gore Verbinski was a possible candidate for director before Spielberg decided to direct.
  Fact 2.5: Lasse Hallström was a possible candidate for director before Spielberg decided to direct.
  Fact 2.6: Miloš Forman was a possible candidate for director before Spielberg decided to direct.
  Fact 2.7: Cameron Crowe was a possible candidate for director before Spielberg decided to direct.
  Fact 2.8: Filming took place from February to May 2002.
  Fact 2.9: The film was a financial success.
  Fact 2.10: The film was a critical success.
  Fact 2.11: The film was received positively by both critics and Abagnale.

Retrieved items:
<item 1>
Catch Me If You Can
Jump up ^ Mick LaSalle ( December 25 , 2002 ) . `` Holiday Movies '' . San Francisco Chronicle . Retrieved July 3 , 2008 . Jump up ^ Stephen Hunter ( December
25 , 2002 ) . `` A Merry Chase '' . The Washington Post . Retrieved July 3 , 2008 . Jump up ^ Berardinelli , James . `` Catch Me If You Can '' . ReelViews.net .
Retrieved July 3 , 2008 . Jump up ^ Travers , Peter ( January 2 , 2003 ) . `` Catch Me If You Can '' . Rolling Stone . Archived from the original on April 19 ,
2008 . Retrieved July 3 , 2008 . Jump up ^ `` 74th Academy Awards '' . Internet Movie Database . Retrieved July 3 , 2008 . Jump up ^ `` 56th BAFTA Awards '' .
Internet Movie Database . Retrieved July 3 , 2008 . Jump up ^ `` Golden Globes : 2003 '' . Internet Movie Database .
</item 1>

<item 2>
Catch Me If You Can
Jump up ^ Josef Adalian ( December 10 , 2002 ) . `` Inside Move : Net game for movie link '' . Variety . Retrieved June 30 , 2008 . Jump up ^ `` H'w 'd plays '
Catch ' '' . Variety . December 18 , 2002 . Retrieved June 30 , 2008 . Jump up ^ `` Catch Me If You Can ( 2002 ) '' . Box Office Mojo . Internet Movie Database
. Retrieved June 29 , 2008 . Jump up ^ `` 2002 Yearly Box Office Results '' . Box Office Mojo . Internet Movie Database . Retrieved June 29 , 2008 . Jump up ^
`` Catch Me If You Can '' . Rotten Tomatoes . Flixter . Retrieved June 29 , 2008 . Jump up ^ Ebert , Roger . `` Catch Me If You Can '' . Chicago Sun - Times .
Retrieved July 3 , 2008 . Jump up ^ Mick LaSalle ( December 25 , 2002 ) .
</item 2>

<item 3>
Catch Me If You Can
Jump up ^ Brian Linder ( May 2 , 2002 ) . `` Spielly Update : ' Report ' , ' Catch Me ' '' . IGN . Retrieved July 1 , 2008 . Jump up ^ Army Archerd ( May 14 ,
2002 ) . `` ' Sierra Madre ' inspires ' Spider - Man ' helmer '' . Variety . Retrieved July 1 , 2008 . ^ Jump up to : Stax ( November 15 , 2001 ) . `` The Man
Behind ' Catch Me If You Can ' '' . IGN . Retrieved July 1 , 2008 . ^ Jump up to : Steve Head ( December 17 , 2002 ) . `` An Interview with Steven Spielberg ''
. IGN . Retrieved June 30 , 2008 . Jump up ^ Claude Brodesser ( August 28 , 2001 ) . `` D'Works tracking top cop for Catch '' . Variety . Retrieved June 30 ,
2008 . Jump up ^ Josef Adalian ( December 10 , 2002 ) .
</item 3>

<item 4>
Catch Me If You Can
Catch Me If You Can - wikipedia Catch Me If You Can Jump to : navigation , search This article is about the 2002 film . For other uses , see Catch Me If You Can
( disambiguation ) . Catch Me If You Can Theatrical release poster Directed by Steven Spielberg Produced by Steven Spielberg Walter F. Parkes Screenplay by Jeff
Nathanson Based on Catch Me If You Can by Frank Abagnale and Stan Redding Starring Leonardo DiCaprio Tom Hanks Music by John Williams Cinematography Janusz
Kamiński Edited by Michael Kahn Production company Amblin Entertainment Parkes / MacDonald Productions Distributed by DreamWorks Pictures Release date December
25 , 2002 ( 2002 - 12 - 25 ) Running time 141 minutes Country United States Language English Budget $52 million Box office $352.1 million Catch Me If You Can is
a 2002 American biographical crime film directed and co-produced by Steven Spielberg from a screenplay by Jeff Nathanson .
</item 4>

<item 5>
Catch Me If You Can
Williams also earned a Grammy Award nomination . Elements of the film were later parodied in The Simpsons episode `` Catch ' Em If You Can '' . Home media (
edit ) Catch Me If You Can was released on DVD on May 6 , 2003 and on Blu - ray on December 4 , 2012 . Musical adaptation ( edit ) Main article : Catch Me If
You Can ( musical ) A musical adaptation of the same name premiered at the 5th Avenue Theatre in Seattle , Washington in July 2009 , starring Aaron Tveit and
Norbert Leo Butz . It began previews on Broadway at the Neil Simon Theatre on March 11 , 2011 and officially opened April 10 , 2011 . The musical was nominated
for four Tony Awards , including Best Musical . See also ( edit ) The Great Impostor , a 1961 film based on the story of an impostor named Ferdinand Waldo
Demara . The Pretender , a TV series References ( edit ) Jump up ^ `` CATCH ME IF YOU CAN ( 12A ) '' . British Board of Film Classification . December 13 , 2002
.
</item 5>

<item 6>
Catch Me If You Can
British Board of Film Classification . December 13 , 2002 . Retrieved February 13 , 2016 . Jump up ^ Van Luling , Todd ( October 17 , 2014 ) . `` 11 Easter Eggs
You Never Noticed In Your Favorite Movies '' . The Huffington Post . TheHuffingtonPost.com , Inc . Retrieved January 29 , 2015 . ^ Jump up to : Frank Abagnale (
September 3 , 2002 ) . `` Comments '' . Abagnale & Associates . Archived from the original on February 16 , 2009 . Retrieved June 30 , 2008 . ^ Jump up to :
Claude Brodesser ; Dana Harris ( August 21 , 2001 ) . `` D'Works to play ' Catch ' '' . Variety . Retrieved June 30 , 2008 . Jump up ^ Charles Lyons ; Dade
Hayes ( January 8 , 2002 ) . `` D'Works sets play date for pricey ' Catch ' '' . Variety . Retrieved June 29 , 2008 .
</item 6>

<item 7>
Catch Me If You Can
wikipedia.org/w/index.php?title=Catch_Me_If_You_Can&oldid=821436887 '' Categories : 2002 films English - language films 2000s biographical films 2000s crime
drama films Amblin Entertainment films American biographical films American chase films American crime drama films American films Biographical films about
fraudsters Crime films based on actual events Drama films based on actual events DreamWorks Pictures films Films scored by John Williams Films about con artists
Films about identity theft Films based on biographies Films directed by Steven Spielberg Films set in Atlanta Films set in California Films set in Florida Films
set in France Films set in Louisiana Films set in Westchester County , New York Films set in New York City Films set in the 1960s Films shot in California Films
shot in Montreal Films produced by Steven Spielberg True crime films Fraud in fiction Hidden categories : Webarchive template wayback links Use mdy dates from
October 2015 Good articles Wikipedia articles with GND identifiers Talk Contents About Wikipedia Wikiquote বাংলা Български Català Čeština Dansk Deutsch Español
Euskara فارسی Français Galego 한국어
</item 7>

<item 8>
Catch Me If You Can
Frank Abagnale , Jr. and Stan Redding . Catch Me If You Can : The Amazing True Story of the Youngest and Most Daring Con Man in the History of Fun and Profit .
( ISBN 0 - 06 - 052971 - 7 ) . External links ( edit ) Wikiquote has quotations related to : Catch Me If You Can Catch Me If You Can on IMDb Catch Me If You Can
at AllMovie Catch Me If You Can at the TCM Movie Database Catch Me If You Can at the American Film Institute Catalog Catch Me If You Can at Box Office Mojo
Catch Me If You Can at Rotten Tomatoes Catch Me If You Can at Metacritic An Interview with Leonardo DiCaprio - Movies Feature at IGN Official website for Catch
Me If You Can the musical ( hide ) Steven Spielberg Filmography Awards and nominations Films directed Firelight ( 1964 ) Slipstream ( 1967 ) Amblin ' ( 1968 )
Night Gallery ( `` Eyes '' segment , 1969 ) L.A.
</item 8>

<item 9>
Catch Me If You Can
The film is based on the life of Frank Abagnale , who , before his 19th birthday , successfully performed cons worth millions of dollars by posing as a Pan
American World Airways pilot , a Georgia doctor and a Louisiana parish prosecutor . His primary crime was check fraud ; he became so experienced that the FBI
eventually turned to him for help in catching other checking forgers . The film stars Leonardo DiCaprio and Tom Hanks , with Christopher Walken , Martin Sheen ,
and Nathalie Baye in supporting roles . Development for the film started in 1980 , but did not progress until 1997 , when the film rights to Abagnale 's book
were sold to Spielberg 's DreamWorks . David Fincher , Gore Verbinski , Lasse Hallström , Miloš Forman , and Cameron Crowe had all been possible candidates for
director before Spielberg decided to direct . Filming took place from February to May 2002 . The film was a financial and critical success , and was received
positively by both critics and Abagnale .
</item 9>

<item 10>
Catch Me If You Can
The marketing department was careful to market the film as `` inspired by a true story '' in order to avoid controversy similar to that surrounding A Beautiful
Mind ( 2001 ) and The Hurricane ( 1999 ) , both of which deviated from history . The premiere took place at Westwood , Los Angeles , California on December 18 ,
2002 . Box Office ( edit ) Catch Me If You Can was released on December 25 , 2002 , earning slightly above $30 million in 3,225 theaters during its opening
weekend . The film went on to gross $164.6 million in North America and $187.5 million in foreign countries , coming at a worldwide total of $352.1 million .
The film was a financial success , recouping the $52 million budget six times over . Catch Me If You Can was the eleventh highest - grossing film of 2002 .
Minority Report ( also directed by Spielberg ) was tenth highest . Critical response ( edit ) On Rotten Tomatoes , the film has a certified fresh rating of 96 %
, based on 197 reviews , with an average rating of 7.9 / 10 .
</item 10>
=== END ITEM id=93185214091729a4 ===
