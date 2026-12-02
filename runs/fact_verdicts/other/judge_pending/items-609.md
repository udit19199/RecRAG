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

=== ITEM id=a4cba64ada693abd ===
Gold sentences and facts:
Sentence 0: The Pan-American Highway is a network of roads measuring about 30,000 kilometres ( 19,000 mi ) in total length . Except for a rainforest break of approximately 160 km ( 100 mi ) , called the Darién Gap , the road links almost all of the Pacific coastal countries of the Americas in a connected highway system . According to Guinness World Records , the Pan-American Highway is the world 's longest `` motorable road '' . However , because of the Darién Gap , it is not possible to cross between South America and Central America with conventional highway vehicles . Without an all - terrain vehicle , it is necessary to circumnavigate this terrestrial stretch by sea .
  Fact 0.0: The Pan-American Highway is a network of roads.
  Fact 0.1: The Pan-American Highway measures about 30,000 kilometres (19,000 mi) in total length.
  Fact 0.2: The Pan-American Highway has a rainforest break of approximately 160 km (100 mi).
  Fact 0.3: The rainforest break of the Pan-American Highway is called the Darién Gap.
  Fact 0.4: Apart from the Darién Gap, the Pan-American Highway links almost all of the Pacific coastal countries of the Americas.
  Fact 0.5: The Pan-American Highway links those countries in a connected highway system.
  Fact 0.6: According to Guinness World Records, the Pan-American Highway is the world's longest 'motorable road'.
  Fact 0.7: Because of the Darién Gap, it is not possible to cross between South America and Central America with conventional highway vehicles.
  Fact 0.8: Without an all-terrain vehicle, it is necessary to go around the terrestrial stretch of the Darién Gap by sea.

Retrieved items:
<item 1>
Pan-American Highway
The section of Interstate 35 in San Antonio , Texas is referred to as the Pan Am Expressway by locals . I - 35 is a northerly continuation of Mexico Highway 85
, the original official Mexican route , ending in Duluth , Minnesota , where Minnesota State Highway 61 continues to the Canada -- US border near Thunder Bay ,
Ontario . As a result , the Trans - Canada Highway from Alberta to Thunder Bay has been considered as a possible route for the Pan-American Highway . Interstate
25 in Albuquerque , New Mexico , was named the Pan-American Freeway , as an extension of highway 45 , the Mexican spur linking El Paso to the original route
along highway 85 north of Mexico City . This portion of I - 25 largely follows the historic Camino Real , and thus serves a culturally significant portion of
the Pan American system . Like I - 35 , the complete route of Interstate 25 is an official northerly continuation towards Alberta , where Highway 2 provides a
direct ( but unofficial ) link to the Alaska Highway . The Pan American Highway Association claims U.S.
</item 1>

<item 2>
Pan-American Highway
The official route of the Pan-American Highway through Mexico ( where it is known as the Inter-American Highway ) starts at Nuevo Laredo , Tamaulipas ( opposite
Laredo , Texas ) and goes south to Mexico City along Mexican Federal Highway 85 . Later branches were built to the border as follows : Nogales spur -- Mexican
Federal Highway 15 from Mexico City El Paso spur -- Mexican Federal Highway 45 from Highway 85 north of Mexico City to Ciudad Juárez , Chihuahua ) Eagle Pass
spur -- unknown , possibly Mexican Federal Highway 57 from Mexico City to Piedras Negras , Coahuila Pharr spur -- Mexican Federal Highway 40 from Monterrey to
Reynosa , Tamaulipas Brownsville spur -- Mexican Federal Highway 101 from Ciudad Victoria to Matamoros , Tamaulipas From Mexico City to the border with
Guatemala , the highway follows Mexican Federal Highway 190 . Central America ( edit ) Pan-American Highway in Chimaltenango ( Guatemala ) , 2001 .
</item 2>

<item 3>
Pan-American Highway
Pan-American Highway at David , Chiriquí The Pan-American ( or Inter-American ) highway passes through the Central American countries with the highway
designation of CA - 1 ( Central American Highway 1 ) . In Guatemala , it passes through 10 departments , including The Department Of Guatemala , where it passes
through Guatemala City . In El Salvador , it passes through the cities of Santa Ana , Santa Tecla , Antiguo Cuscatlán , San Salvador , San Martín , San Miguel ,
and crosses the border into Honduras at Amatillo . From Honduras , it passes into Nicaragua , passing though the Nicaraguan cities of Chinandega , Estelí ,
Sebaco Matagalpa , León , and Managua , before entering Costa Rica at Peñas Blancas . In Costa Rica , it passes through Liberia , San José , Cartago , Pérez
Zeledón , Palmares , Neily , before crossing into Panama at Paso Canoas . In Panama , it crosses the Panama Canal via the Centennial Bridge , and ends at Yaviza
, at the edge of the Darién Gap .
</item 3>

<item 4>
Pan-American Highway
Other branches probably exist across the center of South America . Almost all Pan-American sections in Gran Buenos Aires are modern and fast main highways West
Access to Buenos Aires Brazil and Uruguay ( edit ) A continuation of the Pan-American Highway to the Brazilian cities of São Paulo and Rio de Janeiro uses a
ferry from Buenos Aires to Colonia in Uruguay and Uruguay Highway 1 to Montevideo . Uruguay Highway 9 and Brazil Highway 471 route to near Pelotas , from where
Brazil Highway 116 leads to Brazilian main cities . Guyana , Suriname and French Guyana ( edit ) The highway does not have official segments to Belize , Guyana
, Suriname and French Guiana , nor to any of the island nations in the Americas . However , highways from Venezuela link to Brazilian Trans - Amazonian highway
that provides a southwest entrance to Guyana , route to the coast , and follow a coastal route through Suriname to French Guiana . West Indies section ( edit )
Plans have been discussed for including the West Indies in the Pan American Highway system . According to these , a system of ferries would be established to
connect terminal points of the highway .
</item 4>

<item 5>
The Pan-American Highway is a roughly 30,000-kilometre (19,000-mile) network linking nearly all Pacific-coast countries of the Americas. Its main route is
interrupted by the approximately 160-kilometre (100-mile) Darién Gap, a rainforest region without a road connection. Guinness World Records calls it the world’s
longest motorable road. The route has featured in travel writing, including Tim Cahill’s record-setting drive from Argentina to Alaska, and
</item 5>

<item 6>
The Pan-American Highway has disputed southern termini, including Puerto Montt, Quellón, and Ushuaia, and is interrupted by the Darién Gap. Through Mexico and
Central America it is called the Inter-American Highway; Mexico’s main route follows Federal Highway 85 from Nuevo Laredo to Mexico City, with border spurs
including Nogales, Ciudad Juárez, and others. Since 1966, the entire US Interstate system has been designated part of the Pan
</item 6>

<item 7>
Pan-American Highway
However , because of the Darién Gap , it is not possible to cross between South America and Central America with conventional highway vehicles . Without an all
- terrain vehicle , it is necessary to circumnavigate this terrestrial stretch by sea . The Pan-American Highway passes through many diverse climates and
ecological types , from dense jungles , to arid deserts , some of which are passable only during the dry season , and in many regions driving is occasionally
hazardous .
</item 7>

<item 8>
Pan-American Highway
They barely succeeded in thrashing a passage through the extreme terrain . In 1979 a team led by Mark Smith drove standard production CJ7 - model Jeeps from
South to North , traversing the Gap - with difficulty . In June 1984 , Loren and Patty Upton took 741 days slogging , winching , chopping and digging their way
through the inhospitable jungles of the Darién Gap . One proposed option to bridge the gap is a short ferry link from Colombia to a new ferry port in Panama ,
with an extension of the existing Panama highway that would complete the highway without violating these environmental concerns . Southern section ( edit ) Main
article : Pan-American Highway ( South America ) A Vía PanAm shield sign is sometimes found on routes in South American countries ( such as Chile ) associated
with the Pan-American Highway . Sculpture of a native man standing at the entrance of Fusagasugá , Colombia , over the Highway 40 . Colombia and Venezuela (
edit ) The southern part of the highway begins in northwestern Colombia , from where it follows Colombia Highway 62 to Medellín .
</item 8>

<item 9>
Pan-American Highway
Contents ( hide ) 1 Development and construction 2 Countries served 3 Hemispheric overview 4 Northern section 4.1 Alaska , Canada and the contiguous 48 states
of the United States 4.2 Mexico 4.3 Central America 5 Darién Gap 6 Southern section 6.1 Colombia and Venezuela 6.2 Ecuador , Peru , Chile , Argentina and
Paraguay 6.3 Brazil and Uruguay 6.4 Guyana , Suriname and French Guyana 7 West Indies section 8 Art and culture 9 Photo gallery 10 See also 11 References 12
Sources 13 External links Development and construction ( edit ) The concept of an overland route from one tip of the Americas to the other was originally
proposed at the First Pan-American Conference in 1889 as a railroad ; however , this proposal was never realized . The idea of building a highway emerged at the
Fifth International Conference of American States in 1923 . The first conference regarding construction of the highway occurred on October 5 , 1925 .
</item 9>

<item 10>
Pan-American Highway
The Independent ( UK ) . Retrieved 3 August 2010 . Sources ( edit ) Plan Federal Highway System , New York Times May 15 , 1932 page XX7 Reported from the Motor
World , New York Times January 26 , 1936 page XX6 Hemisphere Road is Nearer Reality , New York Times January 7 , 1953 page 58 1997 -- 98 AAA Caribbean , Central
America and South America map Popular Mechanics , March 1943 , Longest Road In The World External links ( edit ) Media related to Pan-American Highway at
Wikimedia Commons Pan-American Highway travel guide from Wikivoyage Geographic data related to Pan-American Highway at OpenStreetMap Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Pan-American_Highway&oldid=838034809 '' Categories : Pan-American Highway Hidden categories : Articles containing
French - language text Articles containing Portuguese - language text Articles containing Spanish - language text Webarchive template wayback links CS1 Spanish
- language sources ( es ) All articles with dead external links Articles with dead external links from March 2018 Articles with permanently dead external links
Pages using div col with deprecated parameters All articles with unsourced statements Articles with
</item 10>

<item 11>
Pan-American Highway
Pan-American Highway - wikipedia Pan-American Highway Jump to : navigation , search `` Panamericana '' redirects here . For the film , see Panamericana ( film )
. Not to be confused with CANAMEX Corridor . The Pan-American Highway from Prudhoe Bay , U.S.A. to Quellón , Chile and Ushuaia , Argentina , with official and
unofficial routes shown in South America , and a few selected unofficial routes shown through the United States and Canada as they existed in the early 1960 's
. In 1966 the new U.S. Interstate highway system brought official status to most previously unofficial routes in the lower 48 states . The Pan-American Highway
is a network of roads measuring about 30,000 kilometres ( 19,000 mi ) in total length . Except for a rainforest break of approximately 160 km ( 100 mi ) ,
called the Darién Gap , the road links almost all of the Pacific coastal countries of the Americas in a connected highway system . According to Guinness World
Records , the Pan-American Highway is the world 's longest `` motorable road '' .
</item 11>

<item 12>
Pan-American Highway
The road had formerly ended at Cañita , Panama , 110 miles ( 180 km ) north of its current end . United States government funding was particularly significant
to complete the high - level Bridge of the Americas over the Panama Canal , during the years when the canal was administered by the United States . Belize was
supposedly included in the route at one time , after it switched to driving on the right . Prior to independence , as British Honduras , it was the only Central
American country to drive on the left side of the road . Darién Gap ( edit ) Map of the Darién Gap and the break in the Pan-American Highway between Yaviza ,
Panama and Turbo , Colombia Main article : Darién Gap The Pan-American Highway is interrupted between Panama and Colombia by a 100 km ( 60 mi ) stretch of
marshland known as the Darién Gap . The highway terminates at Turbo , Colombia and Yaviza , Panama . Because of swamps , marshes , and rivers , construction
would be very expensive . Efforts have been made for decades to eliminate the gap in the Pan-American highway , but have been controversial .
</item 12>

<item 13>
Several U.S. routes are treated as northern extensions of the Pan-American Highway. I-35, called the Pan Am Expressway in San Antonio, continues Mexico’s
Highway 85 to Duluth; Minnesota Highway 61 and the Trans-Canada Highway may extend it to Thunder Bay. Albuquerque’s I-25, the Pan-American Freeway, follows
historic Camino Real and links via Highway 2 toward Alberta and the Alaska Highway. The Association also claims U.S. 81 and I-29
</item 13>

<item 14>
Pan-American Highway
Panamericana -- Pan American Highway -- in Pichincha , Ecuador , near Cashapamba Panamericana -- northern Peru near Pacasmayo Panamericana near Puerto De Lomas
, Peru Panamericana in the Atacama Desert northern Chile GMC Suburban traveled all of the Pan-American Highway . Patagonia , Chile . Panamericana - Pan American
Highway - in the Cordillera de los Andes , southern Ecuador , near to Catacocha , 2500m / 8000 ft Elev . National Route 7 -- Pan-American Highway in Junín ,
Buenos Aires , Argentina See also ( edit ) CANAMEX Corridor Continental 1 Trans - Siberian Highway Buenos Aires References ( edit ) Jump up ^ French : Route /
Autoroute Panaméricaine / Transaméricaine , Portuguese : Rodovia / Auto - estrada Pan-americana , Spanish : Autopista / Carretera / Ruta Panamericana Jump up ^
`` A Gap in the Andes : Image of the Day '' . earthobservatory.nasa.gov. 2015 - 04 - 02 .
</item 14>

<item 15>
Pan-American Highway
The Pan American Highway Association claims U.S. Route 81 from its main point of separation from I - 35 south of McPherson , Kansas , to Watertown , South
Dakota , where it merges with I - 29 running north to the Canada -- US border near Winnipeg . There it links with the Thunder Bay - Alberta section of the Trans
- Canada . Unlike the interstate highways through San Antonio and Albuquerque , the claim for Highway 81 remains unofficial . Beyond Alberta , the Alaska
Highway through Alaska , Yukon and British Columbia is also claimed as a de facto part of the Pan-American Highway , as well as the Dalton Highway in Alaska .
The recently completed Dempster Highway that links Tuktoyaktuk and Inuvik with the Yukon Territory and the rest of Canada also reaches the Arctic Ocean but is
not claimed as part of the Pan-American system . Several intra-North American routes have names that make no direct reference to the Pan-American Highway , in
part because some sections follow highways that are not up to full freeway standard : The CanAm Highway follows Interstate 25 from El Paso to U.S.
</item 15>

<item 16>
Pan-American Highway
Several southern highway termini are claimed to exist , including the cities of Puerto Montt and Quellón in Chile and Ushuaia in Argentina . West and north of
the Darien Gap , it is also known as the Inter-American Highway through Central America and Mexico where it splits into several spurs leading to the Mexico --
US border . The entire Interstate Highway System in the United States has been officially designated part of the Pan American system by the Federal Highway
Administration , although this has never been reflected in any of the official interstate signage . Of the many freeways that make up this very comprehensive
system , there are several that stand out because of their mainly north - south orientation and their links to the main Mexican route and its spurs . These
include the following : Interstate 8 indirectly connects Interstate 19 and its Mexican spur at Nogales with I - 5 and Interstate 15 at San Diego , each of which
leads on separate routes from the latter city towards the Alaska Highway . The north end of I - 5 links indirectly with British Columbia Highway 97 north of the
Canada -- US border . BC 97 becomes the Alaska Highway at Dawson Creek .
</item 16>

<item 17>
Pan-American Highway
Travelers would then be able to ferry from Key West to Havana , drive to the eastern tip of Cuba , ferry to Haiti , drive through Haiti and the Dominican
Republic , and ferry again to Puerto Rico . Included in this system would also be a ferry from the western tip of Cuba to the Yucatán Peninsula . Mexico has
already surveyed a route which will run across the Yucatán , Campeche , and Chiapas to San Cristobal de Las Casas , on the Pan American Highway . ( `` The Pan
American Highway System '' by Travel Division Pan American Union , Washington D.C. October 1947 ) Art and culture ( edit ) Travel writer Tim Cahill wrote a book
, Road Fever , about his record - setting 24 - day drive from Ushuaia in the Argentine province of Tierra del Fuego to Prudhoe Bay in the U.S. state of Alaska
with professional long - distance driver Garry Sowerby , much of their route following the Pan-American Highway . In the British motoring show Top Gear , the
presenters drove on a section of the road in their off - road vehicles in the Bolivian Special .
</item 17>

<item 18>
The Pan-American Highway was first proposed as a railroad in 1889; a highway plan emerged in 1923, with construction discussions beginning in 1925. In 1937, 14
countries signed an agreement to build it, and Mexico completed its section in 1950. The mostly complete system extends from Prudhoe Bay, Alaska, to southern
South America. Its northern route serves nine countries and its southern route eight, with spurs into Bolivia, Brazil, Paraguay, and
</item 18>

<item 19>
Pan-American Highway
The first conference regarding construction of the highway occurred on October 5 , 1925 . Finally , on July 29 , 1937 , Argentina , Bolivia , Chile , Colombia ,
Costa Rica , El Salvador , Guatemala , Honduras , Mexico , Nicaragua , Panama , Peru , Canada , and the United States signed the Convention on the Pan-American
Highway , whereby they agreed to speedy construction , by all adequate means . In 1950 , Mexico became the first Latin American country to complete its portion
of the highway . Countries served ( edit ) Map of the Alaska Highway portion ( in red ) of the Pan-American Highway system . The Northern Pan-American Highway
travels through 9 countries : Canada ( unofficial ) United States ( interstate system official ) Mexico Guatemala El Salvador Honduras Nicaragua Costa Rica
Panama The Southern Pan-American Highway travels through 8 countries : Suriname Guyana Venezuela Colombia Ecuador Peru Chile Argentina Important spurs also lead
into 4 countries : Bolivia Brazil Paraguay Uruguay Hemispheric overview ( edit ) The Pan-American Highway system is physically mostly complete and extends in de
facto terms from Prudhoe Bay , Alaska , in North America to the lower reaches of South America .
</item 19>

<item 20>
Pan-American Highway
In 2003 , Kevin Sanders , a long - distance rider , broke the Guinness World Record for the fastest traversal of the highway by motorcycle in 34 days . Photo
gallery ( edit ) The northern end of the Pan-American Highway at Deadhorse , Alaska Interstate 25 ( Pan-American Freeway ) approaching the Big I interchange in
Albuquerque , New Mexico , USA Pan-American Highway through San Martin , El Salvador . Another view of the Pan-American Highway in El Salvador . Pan-American
Highway in El Salvador between Lourdes and Santa Ana ; this flat 1.5 km long straight section can be used as an airstrip and it was used during El Salvador
Civil War . Highway in Guanacaste , Costa Rica ( going towards the Nicaraguan border , still many kilometres away . ) Pan-American Highway in Tres Rios , Costa
Rica , right before the toll plaza ( about 337 more km to go until the Panamanian border ) .
</item 20>
=== END ITEM id=a4cba64ada693abd ===

=== ITEM id=48632e77ec96b136 ===
Gold sentences and facts:
Sentence 0: State Pre-Prohibition ( prior to 1919 ) Post-Prohibition ( after 1933 ) 1970s / 26th Amendment ( adopted in 1971 ) 1980s / Drinking Age Act of 1984 21st century Alabama Pre 1881 : None 1881 : 21 ( none with consent of parent ) 21 1975 : Lowered to 19 1986 : Raised to 21 21 ( no one underage is allowed consumption Section 28 - 1 ) Alaska ? 21 1970 : Lowered to 19 1984 : Raised to 21 with grandfather clause ( if born before January 1 , 1965 ) 21 Arizona ? 21 1972 : Lowered to 19 1985 : Raised to 21 21 Arkansas Pre 1925 : None 1925 : 21 21 21 21 21 California Pre 1891 : Regulated by municipality / county ( common age was 16 ) 1891 : 18 ( statewide ) 1933 : 21 21 21 21 ( except small amounts for religious ceremonies ) Colorado None 1945 : 18 : for beer 21 : for wine and liquor 18 Raised to 21 in 1987 21 Connecticut ? 21 1972 : Lowered to 18 1982 : Raised to 19 1983 : Raised to 20 1985 : Raised to 21 21 ( exemptions : ( 1 ) a person over age eighteen who is an employee or permit holder under section 30 - 90a and who possesses alcoholic liquor in the course of such person 's employment or business , ( 2 ) a minor who possesses alcoholic liquor on the order of a practicing physician , or ( 3 ) a minor who possesses alcoholic liquor while accompanied by a parent , guardian or spouse of the minor , who has attained the age of twenty - one . Nothing in this subsection shall be construed to burden a person 's exercise of religion under section 3 of article first of the Constitution of the state in violation of subsection ( a ) of section 52 - 571b . Delaware ? 21 1972 : Lowered to 20 1984 : Raised to 21 21 District of Columbia ? 18 : for beer and wine 21 : for liquor 18 : for beer and wine 21 : for liquor 1986 : Raised to 21 with grandfather clause . 21 Florida ? 18 1980 : 19 1985 : Raised to 21 with grandfather clause 21 Georgia ? 21 1972 : Lowered to 18 1984 : Raised to 19 1985 : Raised to 20 1986 : Raised to 21 21 Hawaii ? 21 1972 : Lowered to 18 1986 : Raised to 21 21 Idaho ? 20 : for beer 21 : for wine and liquor 1972 : Lowered to 19 ( all ) 1987 : Raised to 21 in 1987 ( Apr 11 ) with grandfather clause 21 Illinois 1872 : Age of majority ( none with written consent of parent ) pre 1961 : Age of majority 1961 : Raised to 21 1973 : Lowered to 19 : for beer and wine 21 : for liquor 1980 : Raised to 21 21 Indiana ? Post-1934 : 21 21 21 21 Iowa ? 21 1972 : Lowered to 19 in 1972 ( Jul 1 ) 1973 : Lowered to 18 in 1973 ( Jul 1 ) 1978 : Raised to 19 in 1978 ( Jul 1 ) 1986 : Raised to 21 in 1986 ( Jul 1 ) with grandfather clause . 21 Kansas ? 1949 : 18 : for beer and wine with less than 4 % ABV 21 : for liquor 18 : for beer and wine with less than 4 % ABV 21 : for beer and wine with 4 % ABV or more 21 : for liquor 1985 : Raised to 21 21 ( However , anyone under 21 may consume cereal malt beverages with parental supervision on their own property ) Kentucky ? 1938 : 21 21 21 21 Louisiana ? As of 1948 : 18 18 1987 : Raised to 21 de jure in 1987 , but de facto age was still 18 until 1995 due to a sale loophole . 1995 : De facto age raised to 21 in 1995 when loophole was closed . 1996 : In 1996 , briefly lowered by Louisiana Supreme Court to 18 until it reversed its decision , raising to 21 three months later . Other exceptions still remain . 21 ( Exceptions to state law include : For an established religious purpose ; When a person under twenty - one years of age is accompanied by a parent , spouse , or legal guardian twenty - one years of age or older ; For medical purposes when purchased as an over the counter medication , or when prescribed or administered by a licensed physician , pharmacist , dentist , nurse , hospital , or medical institution ; In a private residence , which shall include a residential dwelling and up to twenty contiguous acres , on which the dwelling is located , owned by the same person who owns the dwelling ; The sale , handling , transport , or service in dispensing of any alcoholic beverage pursuant to lawful ownership of an establishment or to lawful employment of a person under twenty - one years of age by a duly licensed manufacturer , wholesaler , or retailer of beverage alcohol . ) Maine ? 21 1969 : Lowered to 20 1972 : Lowered to 18 1977 : Raised to 20 1985 : Raised to 21 21 Maryland ? 21 1974 : Lowered to 18 : for beer and wine 21 : for liquor 1982 : Raised to 21 with grandfather clause 21 ( however anyone can drink when parents , spouses , teachers are present ) Massachusetts ? 21 1973 : Lowered to 18 1979 : Raised to 20 in 1979 ( Apr 16 ) Raised to 21 in 1985 21 Michigan ? 21 1972 : Lowered to 18 in 1972 ( Jan 1 ) 1978 : Raised to 19 in 1978 ( Dec 3 ) 1978 : Raised to 21 in 1978 ( Dec 21 ) , 18 days later . First state to raise age to 21 since it was lowered 21 Minnesota ? 21 1973 : Lowered to 18 ( June 1 ) 1976 : Raised to 19 ( Sept 1 ) First state to raise age after lowering . 1986 : Raised to 21 21 Mississippi ? 1966 : 18 : for beer and wine 21 : for liquor ( alcohol not legalized until 1966 ) 18 Raised to 21 in 1986 21 Missouri ? 1945 : 21 21 21 21 Montana ? 21 1971 : Lowered to 19 1973 : Lowered to 18 1979 : Raised to 19 1987 : Raised to 21 21 Nebraska ? 21 1969 : Lowered to 20 1972 : Lowered to 19 1980 : Raised to 20 1985 : Raised to 21 21 Nevada ? 1933 : 21 21 21 21 New Hampshire ? 21 1973 : Lowered to 18 1979 : Raised to 20 1985 : Raised to 21 21 New Jersey Before 1880 : None Post-1880 : 18 ( penalties only against businesses ) 21 1973 : Lowered to 18 1980 : Raised to 19 1983 : Raised to 21 21 New Mexico ? 1934 : 21 21 21 21 New York 21 18 18 1982 : Raised to 19 in 1982 ( Dec ) 1985 : Raised to 21 in 1985 ( Dec ) 21 North Carolina ? 18 18 : for beer and wine 21 : for liquor 1983 : 19 : for beer and wine 21 : for liquor 1986 : Raised to 21 in 1986 ( Sep 1 ) 21 North Dakota ? 1936 : 21 21 21 21 Ohio ? 1935 : 18 : for 3.2 % ABW beer 21 : for beer stronger than 3.2 % ABW , wine and liquor 18 : for 3.2 % ABW beer 21 : for beer stronger than 3.2 % ABW , wine and liquor 1982 : 19 : for 3.2 % ABW beer 21 : for beer stronger than 3.2 % ABW , wine and liquor 1982 : 19 : beer 21 : wine and liquor 1988 : 21 21 ( However , anyone can drink with parents or legal - age spouse ) Oklahoma ? Men : 21 Women : 18 : 3.2 % ABW beer 21 : for beer stronger than 3.2 % ABW , wine and liquor 1976 : Lowered to 18 ( for 3.2 % ABW beer ) for both sexes in 1976 ( Dec ) Last state to lower the drinking age . 1983 : Raised to 21 21 Oregon ? 1933 : 21 21 21 21 Pennsylvania ? 1935 : 21 21 21 21 Rhode Island ? 21 1970 : Lowered to 18 1980 : Raised to 19 1981 : Raised to 20 1984 : Raised to 21 21 South Carolina 21 1935 : 18 : for beer and wine 21 : for liquor 18 : for beer and wine 21 : for liquor 1984 : 19 : for beer and wine 21 : for liquor 1986 : Raised to 21 21 South Dakota ? 1934 : 21 ( all ) 1939 : Lowered to 18 : for 3.2 % beer Raised to 19 : for 3.2 % beer 1972 : 18 : for beer and wine 21 : for liquor 1984 : 19 : for beer and wine 21 : for liquor 1988 : Raised to 21 21 Tennessee Pre 1881 : None 1881 : 21 21 1964 : Lowered to 18 1979 : Raised to 19 1984 : Raised to 21 21 Texas Pre 1909 : 21 None ( with written permission of parent or guardian ) Post 1909 : 21 21 1973 : Lowered to 18 1981 : Raised to 19 1986 : Raised to 21 in 1986 ( Sep 1 ) 21 Utah ? 1935 : 21 21 21 21 Vermont ? 21 1971 : Lowered to 18 1986 : Raised to 21 21 Virginia ? 21 1974 : Lowered to 18 : for beer and wine ( 21 : for liquor remained ) 1981 : Raised to 19 for off - premises consumption 1983 : Raised to 19 ( all beer ) 1985 : Raised to 21 21 Washington `` Age of majority '' since 1877 21 21 21 21 West Virginia ? 18 : for beer and wine 21 : for liquor 1972 : Lowered to 18 ( all ) 1983 : Raised to 19 ( & 21 for non-residents ) 1986 : Raised to 21 21 Wisconsin 1839 -- 1866 : 18 : for wine and liquor None : for beer Post-1866 : 21 ( all ) 18 : for beer 21 : for wine and spirits 1957 : 21 : for residents of bordering states with age limit 21 . 1963 : Raised to 21 ( off - premises beer sales , remained 18 for on - premises ) . 1972 : Lowered to 18 ( all ) in 1972 ( Mar ) 1977 : Border state restriction lifted . 1984 : Raised to 19 1986 : Raised to 21 ( September 1 , 1986 ) 21 ( however anyone can drink when parents , spouses , teachers are present ) Wyoming ? 21 1973 : Lowered to 19 1988 : Raised to 21 in 1988 ( Jul 1 ) Last state to raise de jure drinking age to 21 21 American Samoa ? ? ? 21 ? 21 Northern Mariana Islands -- -- ? 21 ? 21 Puerto Rico ? 18 18 Kept at 18 despite 10 % highway funding penalty under Drinking Age Act . 18 Virgin Islands ? ? ? 18 18 Guam ? 21 ? 18 18 Raised to 21 in 2010
  Fact 0.0: The table lists each state's drinking age in five periods: pre-Prohibition (prior to 1919), post-Prohibition (after 1933), the 1970s (26th Amendment, adopted in 1971), the 1980s (Drinking Age Act of 1984), and the 21st century.
  Fact 0.1: Alabama had no drinking age before 1881.
  Fact 0.2: Alabama set its drinking age at 21 in 1881, with none with consent of parent.
  Fact 0.3: Alabama's drinking age was 21 after Prohibition.
  Fact 0.4: Alabama lowered its drinking age to 19 in 1975.
  Fact 0.5: Alabama raised its drinking age to 21 in 1986.
  Fact 0.6: Alabama's 21st-century drinking age is 21, and no one underage is allowed consumption under Section 28-1.
  Fact 0.7: Alaska's post-Prohibition drinking age was 21.
  Fact 0.8: Alaska lowered its drinking age to 19 in 1970.
  Fact 0.9: Alaska raised its drinking age to 21 in 1984, with a grandfather clause for those born before January 1, 1965.
  Fact 0.10: Alaska's 21st-century drinking age is 21.
  Fact 0.11: Arizona's post-Prohibition drinking age was 21.
  Fact 0.12: Arizona lowered its drinking age to 19 in 1972.
  Fact 0.13: Arizona raised its drinking age to 21 in 1985.
  Fact 0.14: Arizona's 21st-century drinking age is 21.
  Fact 0.15: Arkansas had no drinking age before 1925.
  Fact 0.16: Arkansas set its drinking age at 21 in 1925.
  Fact 0.17: Arkansas's drinking age stayed at 21 in the post-Prohibition, 1970s, 1980s and 21st-century periods.
  Fact 0.18: California was regulated by municipality or county before 1891, when the common age was 16.
  Fact 0.19: California set a statewide drinking age of 18 in 1891.
  Fact 0.20: California set its drinking age at 21 in 1933.
  Fact 0.21: California's drinking age stayed at 21 after 1933, except small amounts for religious ceremonies.
  Fact 0.22: Colorado had no drinking age before Prohibition.
  Fact 0.23: Colorado set its drinking age in 1945 at 18 for beer and 21 for wine and liquor.
  Fact 0.24: Colorado's drinking age was 18 in the 1970s.
  Fact 0.25: Colorado raised its drinking age to 21 in 1987.
  Fact 0.26: Colorado's 21st-century drinking age is 21.
  Fact 0.27: Connecticut's post-Prohibition drinking age was 21.
  Fact 0.28: Connecticut lowered its drinking age to 18 in 1972.
  Fact 0.29: Connecticut raised its drinking age to 19 in 1982.
  Fact 0.30: Connecticut raised its drinking age to 20 in 1983.
  Fact 0.31: Connecticut raised its drinking age to 21 in 1985.
  Fact 0.32: Connecticut's 21st-century drinking age is 21.
  Fact 0.33: Connecticut exempts a person over 18 who is an employee or permit holder under section 30-90a and who possesses alcoholic liquor in the course of such employment or business.
  Fact 0.34: Connecticut exempts a minor who possesses alcoholic liquor on the order of a practicing physician.
  Fact 0.35: Connecticut exempts a minor who possesses alcoholic liquor while accompanied by a parent, guardian or spouse of the minor who has attained the age of 21.
  Fact 0.36: Connecticut's age limit does not burden a person's exercise of religion under section 3 of article first of the state Constitution in violation of section 52-571b(a).
  Fact 0.37: Delaware's post-Prohibition drinking age was 21.
  Fact 0.38: Delaware lowered its drinking age to 20 in 1972.
  Fact 0.39: Delaware raised its drinking age to 21 in 1984.
  Fact 0.40: Delaware's 21st-century drinking age is 21.
  Fact 0.41: The District of Columbia set its drinking age at 18 for beer and wine and 21 for liquor.
  Fact 0.42: The District of Columbia's 1970s drinking age was 18 for beer and wine and 21 for liquor.
  Fact 0.43: The District of Columbia raised its drinking age to 21 in 1986, with a grandfather clause.
  Fact 0.44: The District of Columbia's 21st-century drinking age is 21.
  Fact 0.45: Florida's drinking age was 18 in the 1970s.
  Fact 0.46: Florida raised its drinking age to 19 in 1980.
  Fact 0.47: Florida raised its drinking age to 21 in 1985, with a grandfather clause.
  Fact 0.48: Florida's 21st-century drinking age is 21.
  Fact 0.49: Georgia's post-Prohibition drinking age was 21.
  Fact 0.50: Georgia lowered its drinking age to 18 in 1972.
  Fact 0.51: Georgia raised its drinking age to 19 in 1984.
  Fact 0.52: Georgia raised its drinking age to 20 in 1985.
  Fact 0.53: Georgia raised its drinking age to 21 in 1986.
  Fact 0.54: Georgia's 21st-century drinking age is 21.
  Fact 0.55: Hawaii's post-Prohibition drinking age was 21.
  Fact 0.56: Hawaii lowered its drinking age to 18 in 1972.
  Fact 0.57: Hawaii raised its drinking age to 21 in 1986.
  Fact 0.58: Hawaii's 21st-century drinking age is 21.
  Fact 0.59: Idaho's post-Prohibition drinking age was 20 for beer and 21 for wine and liquor.
  Fact 0.60: Idaho lowered its drinking age to 19 for all alcohol in 1972.
  Fact 0.61: Idaho raised its drinking age to 21 on April 11, 1987, with a grandfather clause.
  Fact 0.62: Idaho's 21st-century drinking age is 21.
  Fact 0.63: Illinois had a drinking age equal to the age of majority in 1872, with none with written consent of parent.
  Fact 0.64: Illinois's drinking age was the age of majority before 1961.
  Fact 0.65: Illinois raised its drinking age to 21 in 1961.
  Fact 0.66: Illinois lowered its drinking age to 19 for beer and wine in 1973, and kept 21 for liquor.
  Fact 0.67: Illinois raised its drinking age to 21 in 1980.
  Fact 0.68: Illinois's 21st-century drinking age is 21.
  Fact 0.69: Indiana's drinking age has been 21 since 1934.
  Fact 0.70: Indiana's drinking age was 21 in the 1970s, 1980s and 21st century.
  Fact 0.71: Iowa's post-Prohibition drinking age was 21.
  Fact 0.72: Iowa lowered its drinking age to 19 on July 1, 1972.
  Fact 0.73: Iowa lowered its drinking age to 18 on July 1, 1973.
  Fact 0.74: Iowa raised its drinking age to 19 on July 1, 1978.
  Fact 0.75: Iowa raised its drinking age to 21 on July 1, 1986, with a grandfather clause.
  Fact 0.76: Iowa's 21st-century drinking age is 21.
  Fact 0.77: Kansas set its post-Prohibition drinking age in 1949 at 18 for beer and wine under 4% ABV and 21 for liquor.
  Fact 0.78: Kansas's 1970s drinking age was 18 for beer and wine under 4% ABV, and 21 for beer and wine at 4% ABV or more and for liquor.
  Fact 0.79: Kansas raised its drinking age to 21 in 1985.
  Fact 0.80: Kansas's 21st-century drinking age is 21, but anyone under 21 may consume cereal malt beverages with parental supervision on their own property.
  Fact 0.81: Kentucky's drinking age was 21 from 1938 onward.
  Fact 0.82: Louisiana's drinking age was 18 as of 1948.
  Fact 0.83: Louisiana's drinking age was 18 in the 1970s.
  Fact 0.84: Louisiana's drinking age was raised to 21 de jure in 1987, but the de facto age stayed at 18 until 1995 because of a sale loophole.
  Fact 0.85: Louisiana's de facto drinking age was raised to 21 in 1995 when the loophole was closed.
  Fact 0.86: In 1996 the Louisiana Supreme Court briefly lowered the drinking age to 18, until it reversed its decision and raised it to 21 three months later.
  Fact 0.87: Louisiana's 21st-century drinking age is 21, with exceptions that remain.
  Fact 0.88: Louisiana's drinking age exception covers an established religious purpose.
  Fact 0.89: Louisiana's drinking age exception covers a person under 21 accompanied by a parent, spouse, or legal guardian who is 21 or older.
  Fact 0.90: Louisiana's drinking age exception covers medical purposes, when purchased as an over-the-counter medication or when prescribed or administered by a licensed physician, pharmacist, dentist, nurse, hospital, or medical institution.
  Fact 0.91: Louisiana's drinking age exception covers a private residence, including a residential dwelling and up to twenty contiguous acres on which the dwelling is located, owned by the same person who owns the dwelling.
  Fact 0.92: Louisiana's drinking age exception covers the sale, handling, transport, or service in dispensing of alcoholic beverages under lawful ownership of an establishment or lawful employment of a person under 21 by a duly licensed manufacturer, wholesaler, or retailer of beverage alcohol.
  Fact 0.93: Maine's post-Prohibition drinking age was 21.
  Fact 0.94: Maine lowered its drinking age to 20 in 1969.
  Fact 0.95: Maine lowered its drinking age to 18 in 1972.
  Fact 0.96: Maine raised its drinking age to 20 in 1977.
  Fact 0.97: Maine raised its drinking age to 21 in 1985.
  Fact 0.98: Maine's 21st-century drinking age is 21.
  Fact 0.99: Maryland's post-Prohibition drinking age was 21.
  Fact 0.100: Maryland lowered its drinking age to 18 for beer and wine in 1974, and kept 21 for liquor.
  Fact 0.101: Maryland raised its drinking age to 21 in 1982, with a grandfather clause.
  Fact 0.102: Maryland's 21st-century drinking age is 21, and anyone can drink when parents, spouses or teachers are present.
  Fact 0.103: Massachusetts's post-Prohibition drinking age was 21.
  Fact 0.104: Massachusetts lowered its drinking age to 18 in 1973.
  Fact 0.105: Massachusetts raised its drinking age to 20 on April 16, 1979.
  Fact 0.106: Massachusetts raised its drinking age to 21 in 1985.
  Fact 0.107: Massachusetts's 21st-century drinking age is 21.
  Fact 0.108: Michigan's post-Prohibition drinking age was 21.
  Fact 0.109: Michigan lowered its drinking age to 18 on January 1, 1972.
  Fact 0.110: Michigan raised its drinking age to 19 on December 3, 1978.
  Fact 0.111: Michigan raised its drinking age to 21 on December 21, 1978, 18 days later.
  Fact 0.112: Michigan was the first state to raise its age to 21 after lowering it.
  Fact 0.113: Michigan's 21st-century drinking age is 21.
  Fact 0.114: Minnesota's post-Prohibition drinking age was 21.
  Fact 0.115: Minnesota lowered its drinking age to 18 on June 1, 1973.
  Fact 0.116: Minnesota raised its drinking age to 19 on September 1, 1976.
  Fact 0.117: Minnesota was the first state to raise its drinking age after lowering it.
  Fact 0.118: Minnesota raised its drinking age to 21 in 1986.
  Fact 0.119: Minnesota's 21st-century drinking age is 21.
  Fact 0.120: Mississippi set a drinking age of 18 for beer and wine and 21 for liquor in 1966, when alcohol was legalized.
  Fact 0.121: Mississippi's drinking age was 18 in the 1970s.
  Fact 0.122: Mississippi raised its drinking age to 21 in 1986.
  Fact 0.123: Mississippi's 21st-century drinking age is 21.
  Fact 0.124: Missouri's drinking age was 21 from 1945 onward.
  Fact 0.125: Montana's post-Prohibition drinking age was 21.
  Fact 0.126: Montana lowered its drinking age to 19 in 1971.
  Fact 0.127: Montana lowered its drinking age to 18 in 1973.
  Fact 0.128: Montana raised its drinking age to 19 in 1979.
  Fact 0.129: Montana raised its drinking age to 21 in 1987.
  Fact 0.130: Montana's 21st-century drinking age is 21.
  Fact 0.131: Nebraska's post-Prohibition drinking age was 21.
  Fact 0.132: Nebraska lowered its drinking age to 20 in 1969.
  Fact 0.133: Nebraska lowered its drinking age to 19 in 1972.
  Fact 0.134: Nebraska raised its drinking age to 20 in 1980.
  Fact 0.135: Nebraska raised its drinking age to 21 in 1985.
  Fact 0.136: Nebraska's 21st-century drinking age is 21.
  Fact 0.137: Nevada's drinking age was 21 from 1933 onward.
  Fact 0.138: New Hampshire's post-Prohibition drinking age was 21.
  Fact 0.139: New Hampshire lowered its drinking age to 18 in 1973.
  Fact 0.140: New Hampshire raised its drinking age to 20 in 1979.
  Fact 0.141: New Hampshire raised its drinking age to 21 in 1985.
  Fact 0.142: New Hampshire's 21st-century drinking age is 21.
  Fact 0.143: New Jersey had no drinking age before 1880.
  Fact 0.144: New Jersey set a drinking age of 18 after 1880, with penalties only against businesses.
  Fact 0.145: New Jersey's post-Prohibition drinking age was 21.
  Fact 0.146: New Jersey lowered its drinking age to 18 in 1973.
  Fact 0.147: New Jersey raised its drinking age to 19 in 1980.
  Fact 0.148: New Jersey raised its drinking age to 21 in 1983.
  Fact 0.149: New Jersey's 21st-century drinking age is 21.
  Fact 0.150: New Mexico's drinking age was 21 from 1934 onward.
  Fact 0.151: New York's pre-Prohibition drinking age was 21.
  Fact 0.152: New York's post-Prohibition drinking age was 18.
  Fact 0.153: New York's drinking age was 18 in the 1970s.
  Fact 0.154: New York raised its drinking age to 19 in December 1982.
  Fact 0.155: New York raised its drinking age to 21 in December 1985.
  Fact 0.156: New York's 21st-century drinking age is 21.
  Fact 0.157: North Carolina's post-Prohibition drinking age was 18.
  Fact 0.158: North Carolina's 1970s drinking age was 18 for beer and wine and 21 for liquor.
  Fact 0.159: North Carolina's 1983 drinking age was 19 for beer and wine and 21 for liquor.
  Fact 0.160: North Carolina raised its drinking age to 21 on September 1, 1986.
  Fact 0.161: North Carolina's 21st-century drinking age is 21.
  Fact 0.162: North Dakota's drinking age was 21 from 1936 onward.
  Fact 0.163: Ohio's pre-Prohibition drinking age is unknown.
  Fact 0.164: Ohio set its post-Prohibition drinking age in 1935 at 18 for 3.2% ABW beer and 21 for beer stronger than 3.2% ABW, wine and liquor.
  Fact 0.165: Ohio's 1970s drinking age was 18 for 3.2% ABW beer and 21 for beer stronger than 3.2% ABW, wine and liquor.
  Fact 0.166: In 1982 Ohio set the age at 19 for 3.2% ABW beer and 21 for beer stronger than 3.2% ABW, wine and liquor.
  Fact 0.167: A second 1982 Ohio entry set the age at 19 for beer and 21 for wine and liquor.
  Fact 0.168: Ohio raised its drinking age to 21 in 1988.
  Fact 0.169: Ohio's 21st-century drinking age is 21, and anyone can drink with parents or a legal-age spouse.
  Fact 0.170: Oklahoma's drinking age was 21 for men and 18 for women for 3.2% ABW beer, and 21 for beer stronger than 3.2% ABW, wine and liquor.
  Fact 0.171: Oklahoma lowered its drinking age to 18 for 3.2% ABW beer for both sexes in December 1976.
  Fact 0.172: Oklahoma was the last state to lower the drinking age.
  Fact 0.173: Oklahoma raised its drinking age to 21 in 1983.
  Fact 0.174: Oklahoma's 21st-century drinking age is 21.
  Fact 0.175: Oregon's drinking age was 21 from 1933 onward.
  Fact 0.176: Pennsylvania's drinking age was 21 from 1935 onward.
  Fact 0.177: Rhode Island's post-Prohibition drinking age was 21.
  Fact 0.178: Rhode Island lowered its drinking age to 18 in 1970.
  Fact 0.179: Rhode Island raised its drinking age to 19 in 1980.
  Fact 0.180: Rhode Island raised its drinking age to 20 in 1981.
  Fact 0.181: Rhode Island raised its drinking age to 21 in 1984.
  Fact 0.182: Rhode Island's 21st-century drinking age is 21.
  Fact 0.183: South Carolina's pre-Prohibition drinking age was 21.
  Fact 0.184: South Carolina set its post-Prohibition drinking age in 1935 at 18 for beer and wine and 21 for liquor.
  Fact 0.185: South Carolina's 1970s drinking age was 18 for beer and wine and 21 for liquor.
  Fact 0.186: South Carolina's 1984 drinking age was 19 for beer and wine and 21 for liquor.
  Fact 0.187: South Carolina raised its drinking age to 21 in 1986.
  Fact 0.188: South Carolina's 21st-century drinking age is 21.
  Fact 0.189: South Dakota's drinking age was 21 for all alcohol in 1934.
  Fact 0.190: South Dakota lowered its drinking age to 18 for 3.2% beer in 1939 and raised it to 19 for 3.2% beer.
  Fact 0.191: South Dakota's 1972 drinking age was 18 for beer and wine and 21 for liquor.
  Fact 0.192: South Dakota's 1984 drinking age was 19 for beer and wine and 21 for liquor.
  Fact 0.193: South Dakota raised its drinking age to 21 in 1988.
  Fact 0.194: South Dakota's 21st-century drinking age is 21.
  Fact 0.195: Tennessee had no drinking age before 1881.
  Fact 0.196: Tennessee set its drinking age at 21 in 1881.
  Fact 0.197: Tennessee's post-Prohibition drinking age was 21.
  Fact 0.198: Tennessee lowered its drinking age to 18 in 1964.
  Fact 0.199: Tennessee raised its drinking age to 19 in 1979.
  Fact 0.200: Tennessee raised its drinking age to 21 in 1984.
  Fact 0.201: Tennessee's 21st-century drinking age is 21.
  Fact 0.202: Texas's drinking age was 21 before 1909, with none with written permission of parent or guardian.
  Fact 0.203: Texas's drinking age was 21 after 1909 and after Prohibition.
  Fact 0.204: Texas lowered its drinking age to 18 in 1973.
  Fact 0.205: Texas raised its drinking age to 19 in 1981.
  Fact 0.206: Texas raised its drinking age to 21 on September 1, 1986.
  Fact 0.207: Texas's 21st-century drinking age is 21.
  Fact 0.208: Utah's drinking age was 21 from 1935 onward.
  Fact 0.209: Vermont's post-Prohibition drinking age was 21.
  Fact 0.210: Vermont lowered its drinking age to 18 in 1971.
  Fact 0.211: Vermont raised its drinking age to 21 in 1986.
  Fact 0.212: Vermont's 21st-century drinking age is 21.
  Fact 0.213: Virginia's post-Prohibition drinking age was 21.
  Fact 0.214: Virginia lowered its drinking age to 18 for beer and wine in 1974, while 21 for liquor remained.
  Fact 0.215: Virginia raised its drinking age to 19 for off-premises consumption in 1981.
  Fact 0.216: Virginia raised its drinking age to 19 for all beer in 1983.
  Fact 0.217: Virginia raised its drinking age to 21 in 1985.
  Fact 0.218: Virginia's 21st-century drinking age is 21.
  Fact 0.219: Washington's drinking age has been the age of majority since 1877.
  Fact 0.220: Washington's drinking age was 21 from after Prohibition onward.
  Fact 0.221: West Virginia's post-Prohibition drinking age was 18 for beer and wine and 21 for liquor.
  Fact 0.222: West Virginia lowered its drinking age to 18 for all alcohol in 1972.
  Fact 0.223: West Virginia raised its drinking age to 19 in 1983, and to 21 for non-residents.
  Fact 0.224: West Virginia raised its drinking age to 21 in 1986.
  Fact 0.225: West Virginia's 21st-century drinking age is 21.
  Fact 0.226: Wisconsin's drinking age was 18 for wine and liquor, with none for beer, from 1839 to 1866.
  Fact 0.227: Wisconsin set its drinking age at 21 for all alcohol after 1866.
  Fact 0.228: Wisconsin's post-Prohibition drinking age was 18 for beer and 21 for wine and spirits.
  Fact 0.229: In 1957 Wisconsin set a 21 limit for residents of bordering states with an age limit of 21.
  Fact 0.230: In 1963 Wisconsin raised its age to 21 for off-premises beer sales, while it remained 18 for on-premises.
  Fact 0.231: Wisconsin lowered its drinking age to 18 for all alcohol in March 1972.
  Fact 0.232: Wisconsin lifted the border state restriction in 1977.
  Fact 0.233: Wisconsin raised its drinking age to 19 in 1984.
  Fact 0.234: Wisconsin raised its drinking age to 21 on September 1, 1986.
  Fact 0.235: Wisconsin's 21st-century drinking age is 21, and anyone can drink when parents, spouses or teachers are present.
  Fact 0.236: Wyoming's post-Prohibition drinking age was 21.
  Fact 0.237: Wyoming lowered its drinking age to 19 in 1973.
  Fact 0.238: Wyoming raised its drinking age to 21 on July 1, 1988.
  Fact 0.239: Wyoming was the last state to raise its de jure drinking age to 21.
  Fact 0.240: Wyoming's 21st-century drinking age is 21.
  Fact 0.241: American Samoa's listed drinking age is 21.
  Fact 0.242: The Northern Mariana Islands' listed drinking age is 21.
  Fact 0.243: Puerto Rico's post-Prohibition drinking age was 18.
  Fact 0.244: Puerto Rico's 1970s drinking age was 18.
  Fact 0.245: Puerto Rico kept its drinking age at 18 despite a 10% highway funding penalty under the Drinking Age Act.
  Fact 0.246: Puerto Rico's 21st-century drinking age is 18.
  Fact 0.247: The Virgin Islands' drinking age was 18 in the 1980s and in the 21st century.
  Fact 0.248: Guam's listed drinking age includes 21 and 18.
  Fact 0.249: Guam's 1980s and 21st-century drinking age was 18.
  Fact 0.250: Guam raised its drinking age to 21 in 2010.
Sentence 1: From 1976 to 1983 , several states voluntarily raised their purchase ages to 19 ( or , less commonly , 20 or 21 ) , in part to combat drunk driving fatalities . In 1984 , Congress passed the National Minimum Drinking Age Act , which required states to raise their ages for purchase and public possession to 21 by October 1986 or lose 10 % of their federal highway funds . By mid-1988 , all 50 states and the District of Columbia had raised their purchase ages to 21 ( but not Puerto Rico , Guam , or the Virgin Islands , see Additional Notes below ) . South Dakota and Wyoming were the final two states to comply with the age 21 mandate . The current drinking age of 21 remains a point of contention among many Americans , because of it being higher than the age of majority ( 18 in most states ) and higher than the drinking ages of most other countries . The National Minimum Drinking Age Act is also seen as a congressional sidestep of the tenth amendment . Although debates have not been highly publicized , a few states have proposed legislation to lower their drinking age , while Guam has raised its drinking age to 21 in July 2010 .
  Fact 1.0: From 1976 to 1983, several states voluntarily raised their purchase ages to 19 (or, less commonly, 20 or 21).
  Fact 1.1: The voluntary purchase-age increases from 1976 to 1983 were in part to combat drunk driving fatalities.
  Fact 1.2: In 1984 Congress passed the National Minimum Drinking Age Act.
  Fact 1.3: The National Minimum Drinking Age Act required states to raise their ages for purchase and public possession to 21 by October 1986 or lose 10% of their federal highway funds.
  Fact 1.4: By mid-1988, all 50 states and the District of Columbia had raised their purchase ages to 21.
  Fact 1.5: Puerto Rico, Guam, and the Virgin Islands had not raised their purchase ages to 21 by mid-1988.
  Fact 1.6: South Dakota and Wyoming were the final two states to comply with the age 21 mandate.
  Fact 1.7: The current drinking age of 21 remains a point of contention among many Americans.
  Fact 1.8: The current drinking age of 21 is higher than the age of majority, which is 18 in most states.
  Fact 1.9: The current drinking age of 21 is higher than the drinking ages of most other countries.
  Fact 1.10: The National Minimum Drinking Age Act is seen as a congressional sidestep of the tenth amendment.
  Fact 1.11: Debates over the drinking age have not been highly publicized.
  Fact 1.12: A few states have proposed legislation to lower their drinking age.
  Fact 1.13: Guam raised its drinking age to 21 in July 2010.

Retrieved items:
<item 1>
U.S. history of alcohol minimum purchase age by state
1983 : Raised to 21 21 Oregon ? 1933 : 21 21 21 21 Pennsylvania ? 1935 : 21 21 21 21 Rhode Island ? 21 1970 : Lowered to 18 1980 : Raised to 19 1981 : Raised to
20 1984 : Raised to 21 21 South Carolina 21 1935 : 18 : for beer and wine 21 : for liquor 18 : for beer and wine 21 : for liquor 1984 : 19 : for beer and wine
21 : for liquor 1986 : Raised to 21 21 South Dakota ?
</item 1>

<item 2>
Hawaii
Hawaii home values were the highest of all states , including California with a median home value of US $211,500 . Research from the National Association of
Realtors places the 2010 median sale price of a single family home in Honolulu , Hawaii , at US $607,600 and the U.S. median sales price at US $173,200 . The
sale price of single family homes in Hawaii was the highest of any U.S. city in 2010 , just above that of the Silicon Valley area of California ( US $602,000 )
. Hawaii 's very high cost of living is the result of several interwoven factors of the global economy in addition to domestic U.S. government trade policy .
Like other regions with desirable weather throughout the year , such as areas of California , Arizona and Florida , Hawaii 's residents can be considered to be
subject to a `` Sunshine tax '' . This situation is further exacerbated by the natural factors of geography and world distribution that lead to higher prices
for goods due to increased shipping costs , a problem which many island states and territories suffer from as well .
</item 2>

<item 3>
U.S. history of alcohol minimum purchase age by state
1934 : 21 ( all ) 1939 : Lowered to 18 : for 3.2 % beer Raised to 19 : for 3.2 % beer 1972 : 18 : for beer and wine 21 : for liquor 1984 : 19 : for beer and
wine 21 : for liquor 1988 : Raised to 21 21 Tennessee Pre 1881 : None 1881 : 21 21 1964 : Lowered to 18 1979 : Raised to 19 1984 : Raised to 21 21 Texas Pre
1909 : 21 None ( with written permission of parent or guardian ) Post 1909 : 21 21 1973 : Lowered to 18 1981 : Raised to 19 1986 : Raised to 21 in 1986 ( Sep 1
) 21 Utah ? 1935 : 21 21 21 21 Vermont ? 21 1971 : Lowered to 18 1986 : Raised to 21 21 Virginia ?
</item 3>

<item 4>
U.S. history of alcohol minimum purchase age by state
1938 : 21 21 21 21 Louisiana ? As of 1948 : 18 18 1987 : Raised to 21 de jure in 1987 , but de facto age was still 18 until 1995 due to a sale loophole . 1995 :
De facto age raised to 21 in 1995 when loophole was closed . 1996 : In 1996 , briefly lowered by Louisiana Supreme Court to 18 until it reversed its decision ,
raising to 21 three months later . Other exceptions still remain .
</item 4>

<item 5>
U.S. history of alcohol minimum purchase age by state
Eugene Register - Guard . Associated Press . April 15 , 1979 . p. 16A . Jump up ^ `` Senate of Massachusetts Sets 19 as Drinking Age '' . New York Times .
February 18 , 1979 . Jump up ^ Hingson , RW ; Scotch , N ; Mangione , T ; Meyers , A ; Glantz , L ; Heeren , T ; Lin , N ; Mucatel , M ; Pierce , G ( 1983 ) .
`` Impact of legislation raising the legal drinking age in Massachusetts from 18 to 20 '' . American Journal of Public Health . 73 ( 2 ) : 163 -- 170 . doi :
10.2105 / AJPH. 73.2. 163 . PMC 1650505 . PMID 6849474 . Jump up ^ Chicago Daily Defender , January 4 , 1972 , `` Drinking age lowered in Michigan '' ( ProQuest
archive ) . Jump up ^ 1978 State Ballot Issues . ( PDF ) .
</item 5>

<item 6>
U.S. history of alcohol minimum purchase age by state
1934 : 21 21 21 21 New York 21 18 18 1982 : Raised to 19 in 1982 ( Dec ) 1985 : Raised to 21 in 1985 ( Dec ) 21 North Carolina ? 18 18 : for beer and wine 21 :
for liquor 1983 : 19 : for beer and wine 21 : for liquor 1986 : Raised to 21 in 1986 ( Sep 1 ) 21 North Dakota ? 1936 : 21 21 21 21 Ohio ?
</item 6>

<item 7>
U.S. history of alcohol minimum purchase age by state
21 1974 : Lowered to 18 : for beer and wine ( 21 : for liquor remained ) 1981 : Raised to 19 for off - premises consumption 1983 : Raised to 19 ( all beer )
1985 : Raised to 21 21 Washington `` Age of majority '' since 1877 21 21 21 21 West Virginia ? 18 : for beer and wine 21 : for liquor 1972 : Lowered to 18 ( all
) 1983 : Raised to 19 ( & 21 for non-residents ) 1986 : Raised to 21 21 Wisconsin 1839 -- 1866 : 18 : for wine and liquor None : for beer Post-1866 : 21 ( all )
18 : for beer 21 : for wine and spirits 1957 : 21 : for residents of bordering states with age limit 21 . 1963 : Raised to 21 ( off - premises beer sales ,
remained 18 for on - premises ) .
</item 7>

<item 8>
U.S. history of alcohol minimum purchase age by state
18 : for beer and wine 21 : for liquor 18 : for beer and wine 21 : for liquor 1986 : Raised to 21 with grandfather clause . 21 Florida ? 18 1980 : 19 1985 :
Raised to 21 with grandfather clause 21 Georgia ? 21 1972 : Lowered to 18 1984 : Raised to 19 1985 : Raised to 20 1986 : Raised to 21 21 Hawaii ? 21 1972 :
Lowered to 18 1986 : Raised to 21 21 Idaho ? 20 : for beer 21 : for wine and liquor 1972 : Lowered to 19 ( all ) 1987 : Raised to 21 in 1987 ( Apr 11 ) with
grandfather clause 21 Illinois 1872 : Age of majority ( none with written consent of parent ) pre 1961 : Age of majority 1961 : Raised to 21 1973 : Lowered to
19 : for beer and wine 21 : for liquor 1980 : Raised to 21 21 Indiana ?
</item 8>

<item 9>
U.S. history of alcohol minimum purchase age by state
By mid-1988 , all 50 states and the District of Columbia had raised their purchase ages to 21 ( but not Puerto Rico , Guam , or the Virgin Islands , see
Additional Notes below ) . South Dakota and Wyoming were the final two states to comply with the age 21 mandate . The current drinking age of 21 remains a point
of contention among many Americans , because of it being higher than the age of majority ( 18 in most states ) and higher than the drinking ages of most other
countries . The National Minimum Drinking Age Act is also seen as a congressional sidestep of the tenth amendment . Although debates have not been highly
publicized , a few states have proposed legislation to lower their drinking age , while Guam has raised its drinking age to 21 in July 2010 .
</item 9>

<item 10>
U.S. history of alcohol minimum purchase age by state
State Pre-Prohibition ( prior to 1919 ) Post-Prohibition ( after 1933 ) 1970s / 26th Amendment ( adopted in 1971 ) 1980s / Drinking Age Act of 1984 21st century
Alabama Pre 1881 : None 1881 : 21 ( none with consent of parent ) 21 1975 : Lowered to 19 1986 : Raised to 21 21 ( no one underage is allowed consumption
Section 28 - 1 ) Alaska ? 21 1970 : Lowered to 19 1984 : Raised to 21 with grandfather clause ( if born before January 1 , 1965 ) 21 Arizona ?
</item 10>

<item 11>
U.S. history of alcohol minimum purchase age by state
21 1974 : Lowered to 18 : for beer and wine 21 : for liquor 1982 : Raised to 21 with grandfather clause 21 ( however anyone can drink when parents , spouses ,
teachers are present ) Massachusetts ? 21 1973 : Lowered to 18 1979 : Raised to 20 in 1979 ( Apr 16 ) Raised to 21 in 1985 21 Michigan ? 21 1972 : Lowered to 18
in 1972 ( Jan 1 ) 1978 : Raised to 19 in 1978 ( Dec 3 ) 1978 : Raised to 21 in 1978 ( Dec 21 ) , 18 days later . First state to raise age to 21 since it was
lowered 21 Minnesota ? 21 1973 : Lowered to 18 ( June 1 ) 1976 : Raised to 19 ( Sept 1 ) First state to raise age after lowering . 1986 : Raised to 21 21
Mississippi ?
</item 11>

<item 12>
U.S. history of alcohol minimum purchase age by state
1936 : 21 21 21 21 Ohio ? 1935 : 18 : for 3.2 % ABW beer 21 : for beer stronger than 3.2 % ABW , wine and liquor 18 : for 3.2 % ABW beer 21 : for beer stronger
than 3.2 % ABW , wine and liquor 1982 : 19 : for 3.2 % ABW beer 21 : for beer stronger than 3.2 % ABW , wine and liquor 1982 : 19 : beer 21 : wine and liquor
1988 : 21 21 ( However , anyone can drink with parents or legal - age spouse ) Oklahoma ? Men : 21 Women : 18 : 3.2 % ABW beer 21 : for beer stronger than 3.2 %
ABW , wine and liquor 1976 : Lowered to 18 ( for 3.2 % ABW beer ) for both sexes in 1976 ( Dec ) Last state to lower the drinking age . 1983 : Raised to 21 21
Oregon ?
</item 12>

<item 13>
U.S. history of alcohol minimum purchase age by state
Shortly after the ratification of the 21st amendment in December , most states set their purchase ages at 21 since that was the Voting age at the time . Most of
these limits remained constant until the early 1970s . From 1969 to 1976 , some 30 states lowered their purchase ages , generally to 18 . This was primarily
because the voting age was lowered from 21 to 18 in 1971 with the 26th amendment . A lot of states started to lower their minimum drinking age in response ,
most of this occurring in 1972 or 1973 . Twelve states kept their purchase ages at 21 since repeal of Prohibition and never changed them . From 1976 to 1983 ,
several states voluntarily raised their purchase ages to 19 ( or , less commonly , 20 or 21 ) , in part to combat drunk driving fatalities . In 1984 , Congress
passed the National Minimum Drinking Age Act , which required states to raise their ages for purchase and public possession to 21 by October 1986 or lose 10 %
of their federal highway funds .
</item 13>

<item 14>
U.S. history of alcohol minimum purchase age by state
1986 : Raised to 21 21 Mississippi ? 1966 : 18 : for beer and wine 21 : for liquor ( alcohol not legalized until 1966 ) 18 Raised to 21 in 1986 21 Missouri ?
1945 : 21 21 21 21 Montana ? 21 1971 : Lowered to 19 1973 : Lowered to 18 1979 : Raised to 19 1987 : Raised to 21 21 Nebraska ? 21 1969 : Lowered to 20 1972 :
Lowered to 19 1980 : Raised to 20 1985 : Raised to 21 21 Nevada ? 1933 : 21 21 21 21 New Hampshire ? 21 1973 : Lowered to 18 1979 : Raised to 20 1985 : Raised
to 21 21 New Jersey Before 1880 : None Post-1880 : 18 ( penalties only against businesses ) 21 1973 : Lowered to 18 1980 : Raised to 19 1983 : Raised to 21 21
New Mexico ?
</item 14>

<item 15>
U.S. history of alcohol minimum purchase age by state
New York Times . Retrieved 2009 - 09 - 06 . ^ Jump up to : ( 2 ) Exceptions to Minimum Age of 21 for Possession of Alcohol as of January 1 , 2010 , Alcohol
Policy Information System Jump up ^ http://www.legis.la.gov/legis/Law.aspx?d=78725 ^ Jump up to : `` Drinking ages set by the states '' . New York Times . June
27 , 1984 . Jump up ^ The Years of the Rat . Magazine.loyola.edu ( 2009 - 08 - 18 ) . Retrieved on 2011 - 06 - 22 . Jump up ^ Effects of Drunk Driving .
Drivingdrunk.org . Retrieved on 2011 - 06 - 22 . Jump up ^ `` Maryland increases drinking age to 21 '' . Gettysburg Times . Associated Press . February 26 ,
1982 . p. 3 . Jump up ^ `` Legal drinking age going up '' . Eugene Register - Guard . Associated Press .
</item 15>

<item 16>
U.S. history of alcohol minimum purchase age by state
`` Compiled Statutes of New Jersey '' . Soney & Sage -- via Google Books . Jump up ^ `` THE REGION - Drinking Age of 21 Gains in Jersey '' . NYTimes.com . New
Jersey . 1982 - 06 - 11 . Retrieved 2016 - 09 - 10 . Jump up ^ Barbanel , Josh ( May 28 , 1984 ) . `` Raising New York Drinking Age to 21 '' . New York Times .
Jump up ^ `` Drinking Age of 21 Gains in Jersey '' . New York Times . June 11 , 1982 . Retrieved 2010 - 01 - 30 . `` New York will raise its legal age of 18 to
19 on Dec. 4 . Jump up ^ `` New York raising its drinking age to 21 in December '' . New York Times . June 19 , 1985 . Retrieved 2012 - 08 - 20 . The minimum
legal drinking age in New York State is rising from 19 to 21 on Dec. 1 .
</item 16>

<item 17>
U.S. history of alcohol minimum purchase age by state
21 1972 : Lowered to 19 1985 : Raised to 21 21 Arkansas Pre 1925 : None 1925 : 21 21 21 21 21 California Pre 1891 : Regulated by municipality / county ( common
age was 16 ) 1891 : 18 ( statewide ) 1933 : 21 21 21 21 ( except small amounts for religious ceremonies ) Colorado None 1945 : 18 : for beer 21 : for wine and
liquor 18 Raised to 21 in 1987 21 Connecticut ?
</item 17>

<item 18>
U.S. history of alcohol minimum purchase age by state
Post-1934 : 21 21 21 21 Iowa ? 21 1972 : Lowered to 19 in 1972 ( Jul 1 ) 1973 : Lowered to 18 in 1973 ( Jul 1 ) 1978 : Raised to 19 in 1978 ( Jul 1 ) 1986 :
Raised to 21 in 1986 ( Jul 1 ) with grandfather clause . 21 Kansas ? 1949 : 18 : for beer and wine with less than 4 % ABV 21 : for liquor 18 : for beer and wine
with less than 4 % ABV 21 : for beer and wine with 4 % ABV or more 21 : for liquor 1985 : Raised to 21 21 ( However , anyone under 21 may consume cereal malt
beverages with parental supervision on their own property ) Kentucky ? 1938 : 21 21 21 21 Louisiana ?
</item 18>

<item 19>
U.S. history of alcohol minimum purchase age by state
21 1972 : Lowered to 18 1982 : Raised to 19 1983 : Raised to 20 1985 : Raised to 21 21 ( exemptions : ( 1 ) a person over age eighteen who is an employee or
permit holder under section 30 - 90a and who possesses alcoholic liquor in the course of such person 's employment or business , ( 2 ) a minor who possesses
alcoholic liquor on the order of a practicing physician , or ( 3 ) a minor who possesses alcoholic liquor while accompanied by a parent , guardian or spouse of
the minor , who has attained the age of twenty - one . Nothing in this subsection shall be construed to burden a person 's exercise of religion under section 3
of article first of the Constitution of the state in violation of subsection ( a ) of section 52 - 571b . Delaware ? 21 1972 : Lowered to 20 1984 : Raised to 21
21 District of Columbia ?
</item 19>

<item 20>
U.S. history of alcohol minimum purchase age by state
1972 : Lowered to 18 ( all ) in 1972 ( Mar ) 1977 : Border state restriction lifted . 1984 : Raised to 19 1986 : Raised to 21 ( September 1 , 1986 ) 21 (
however anyone can drink when parents , spouses , teachers are present ) Wyoming ? 21 1973 : Lowered to 19 1988 : Raised to 21 in 1988 ( Jul 1 ) Last state to
raise de jure drinking age to 21 21 American Samoa ? ? ? 21 ? 21 Northern Mariana Islands -- -- ? 21 ? 21 Puerto Rico ? 18 18 Kept at 18 despite 10 % highway
funding penalty under Drinking Age Act . 18 Virgin Islands ? ? ? 18 18 Guam ? 21 ? 18 18 Raised to 21 in 2010 Additional Notes ( edit ) Contrary to popular
belief , since the National Minimum Drinking Age Act of 1984 , not all states specifically prohibit minors ' and young adults ' consumption of alcohol in
private settings .
</item 20>
=== END ITEM id=48632e77ec96b136 ===

=== ITEM id=728712eff07a7981 ===
Gold sentences and facts:
Sentence 0: The first installment , Divergent ( 2014 ) , grossed over $288 million worldwide , while the second installment , The Divergent Series : Insurgent ( 2015 ) , grossed over $297 million worldwide . Insurgent was also the first Divergent film to be released in IMAX 3D . The third installment , The Divergent Series : Allegiant ( 2016 ) , grossed $179 million . Thus , the first three films of the series have grossed over $765 million worldwide . A fourth film , The Divergent Series : Ascendant was never made , due to Allegiant 's poor showing at the box office .
  Fact 0.0: Divergent (2014) is the first installment of the Divergent series.
  Fact 0.1: Divergent grossed over $288 million worldwide.
  Fact 0.2: The Divergent Series: Insurgent (2015) is the second installment of the Divergent series.
  Fact 0.3: The Divergent Series: Insurgent grossed over $297 million worldwide.
  Fact 0.4: The Divergent Series: Insurgent was the first Divergent film released in IMAX 3D.
  Fact 0.5: The Divergent Series: Allegiant (2016) is the third installment of the Divergent series.
  Fact 0.6: The Divergent Series: Allegiant grossed $179 million.
  Fact 0.7: The first three films of the Divergent series have grossed over $765 million worldwide in total.
  Fact 0.8: The Divergent Series: Ascendant is a fourth film that was never made.
  Fact 0.9: The Divergent Series: Ascendant was never made due to The Divergent Series: Allegiant's poor showing at the box office.

Retrieved items:
<item 1>
The Divergent Series
I 'm thrilled ! '' The producers said about his casting : `` We took our time to find the right actor to fill the role of Four , and Theo is definitely the
perfect fit . Veronica has crafted a truly iconic character in Four and we can not wait to begin production and bring him and this story to life for millions of
fans around the world . '' Production ( edit ) Filming for the franchise began on April 16 , 2013 . Film Producers Director Screenwriters Novel by Veronica Roth
Divergent Fisher , Lucy Lucy Fisher Douglas Wick Pouya Shabazian Burger , Neil Neil Burger Evan Daugherty Vanessa Taylor Divergent The Divergent Series :
Insurgent Schwentke , Robert Robert Schwentke Akiva Goldsman Brian Duffield Insurgent The Divergent Series : Allegiant Noah Oppenheim Adam Cooper Bill Collage
Allegiant The Divergent Series : Ascendant Lee Toland Krieger Lucy Fisher , Douglas Wick , and Pouya Shabazian have been producers for all four films in the
series . Veronica Roth and Neil Burger have acted as executive producers on the first two films .
</item 1>

<item 2>
The Divergent Series
by Veronica Roth Composer Junkie XL Joseph Trapanese N / A Cinematographer Alwin H. Küchler Florian Ballhaus Editor ( s ) Richard Francis - Bruce Nancy
Richardson Nancy Richardson Stuart Levy Stuart Levy N / A Production companies Red Wagon Entertainment Summit Entertainment Red Wagon Entertainment Summit
Entertainment Mandeville Films Red Wagon Entertainment Mandeville Films N / A Distributor Lionsgate Summit Entertainment N / A Running time 139 minutes 119
minutes 121 minutes TBA Release date March 21 , 2014 March 20 , 2015 March 18 , 2016 TBA Reception ( edit ) Further information on the reception of each film :
Divergent ( film ) § Reception , The Divergent Series : Insurgent § Reception , and The Divergent Series : Allegiant § Reception Though the first two films were
commercially successful , the series as a whole has not been well received by critics . Each successive film release has been rated lower than the previous
release on review aggregator websites . Negative reviews of the third novel Allegiant and the studios ' decision to split it into two films have been blamed for
the third film 's lackluster performance at the box office .
</item 2>

<item 3>
The Divergent Series
For the mathematical use , see Divergent series . The Divergent Series Produced by Lucy Fisher Douglas Wick Pouya Shabazian Based on The Divergent trilogy by
Veronica Roth Starring Shailene Woodley Theo James Zoë Kravitz Miles Teller Ansel Elgort Production company Red Wagon Entertainment Summit Entertainment
Distributed by Summit Entertainment Lionsgate Release date 1 : March 21 , 2014 ( 2014 - 03 - 21 ) 2 : 000000002015 - 03 - 20 - 0000 March 20 , 2015 3 :
000000002016 - 03 - 18 - 0000 March 18 , 2016 4 : Cancelled Running time 379 minutes ( 3 films ) Country United States Language English Budget Total ( 3 films )
: $305 million Box office Total ( 3 films ) : $765,409,015 The Divergent Series is a feature film trilogy based on the Divergent novels by the American author
Veronica Roth . Distributed by Summit Entertainment and Lionsgate Films , the series consists of three science fiction films set in a dystopian society .
</item 3>

<item 4>
The Divergent Series
The Divergent Series : Allegiant ( 2016 ) ( edit ) Main article : The Divergent Series : Allegiant On December 16 , 2013 , Summit Entertainment announced that
the film adaptation of Allegiant would be released on March 18 , 2016 . On April 11 , 2014 , Lionsgate announced that the film adaptation would be split into
two films with the first part titled , The Divergent Series : Allegiant -- Part 1 . The film was then re-titled as The Divergent Series : Allegiant . Tris must
escape with Four and go beyond the wall enclosing Chicago . For the first time ever , they will leave the only city and family they have ever known in order to
find a peaceful solution for their embroiled city . Once outside , old discoveries are quickly rendered meaningless with the revelation of shocking new truths .
Tris must quickly decide who she can trust as a ruthless battle ignites beyond the walls of Chicago . In order to survive , Tris will be forced to make
impossible choices about courage , allegiance , sacrifice and love .
</item 4>

<item 5>
The Divergent Series
The first installment , Divergent ( 2014 ) , grossed over $288 million worldwide , while the second installment , The Divergent Series : Insurgent ( 2015 ) ,
grossed over $297 million worldwide . Insurgent was also the first Divergent film to be released in IMAX 3D . The third installment , The Divergent Series :
Allegiant ( 2016 ) , grossed $179 million . Thus , the first three films of the series have grossed over $765 million worldwide . A fourth film , The Divergent
Series : Ascendant was never made , due to Allegiant 's poor showing at the box office .
</item 5>

<item 6>
The Divergent Series
Cancelled film ( edit ) A Third sequel to the film was initially planned , with a March 2017 release , based on the latter half of the Allegiant book . The
timing was changed to a June 2017 release , with Lee Toland Krieger then attached as the movie 's director . Ascendant ( TV Series ) ( edit ) In July 2016 ,
after the poor performance of the third film at the box office , the producers considered creating the fourth as a television film , which would add new
characters to the story who could continue in a spinoff television series , moving beyond the books . In September 2016 , Shailene Woodley stated on Today that
the film versus television decision was not finalized , and that it was `` a limbo waiting game '' . In the same interview Woodley spoke despairingly of the
chances of her returning to the project in a television format , although noting she would be open to returning to it as a theatrical film . In February 2017 ,
with the producers having confirmed that it would be a television project , it was announced that Woodley had backed out of her starring role .
</item 6>

<item 7>
The Divergent Series
Neil Burger was announced as the director on August 23 , 2012 . Evan Daugherty , who co-wrote the screenplay with Vanessa Taylor , said , `` I get hung up on
the toughness of the movie but of equal importance is the love story between Tris and Four . It 's inherently and inextricably linked to Tris ' character
journey . There will be plenty of sexual tension and chemistry , but it 's important that all of that stuff does n't just feel like it 's thrown in , but that
it all helps Tris grow as a character . '' Daugherty further added , `` It 's tricky because the book is a very packed read with a lot of big ideas . So ,
distilling that into a cool , faithful two - hour movie is challenging . Not only do you have to establish five factions , but you have to acknowledge that
there 's a sixth entity , which is the divergent , and you also have the factionless . So there 's a world that really has to be built out for the big screen
... the movie is going to do it a little more efficiently . ''
</item 7>

<item 8>
The Divergent Series
On December 16 , 2013 , it was announced that Neil Burger , director of Divergent , would not return to direct Insurgent as he was still working on the first
film . On February 13 , 2014 , it was announced that Robert Schwentke was offered the director position for the film and that Akiva Goldsman had been hired to
re-write Duffield 's script . Also in December 2013 , Summit Entertainment announced that the film adaptation of Allegiant , the third and final novel in the
Divergent trilogy , would be released in March 2016 , serving as the finale of the series , which at the time was planned as a trilogy , but on April 11 , 2014
, the studio decided to split the novel into a two - part film , much the like the Harry Potter , Twilight , and Hunger Games franchises did with the finales of
their series .
</item 8>

<item 9>
The Divergent Series
Variety . Jump up ^ `` ' Divergent ' Threequel ' Allegiant ' Taps ' Maze Runner ' Writer ( Exclusive ) '' . Jump up ^ `` ' Insurgent ' Director Robert Schwentke
Returning for ' Allegiant Part 1 ′ ( EXCLUSIVE ) '' . Variety . ^ Jump up to : Mia Galuppo ( September 10 , 2015 ) . `` Final Two ' Divergent ' Films Get New
Titles , Logos '' . The Hollywood Reporter . ( Prometheus Global Media ) . Retrieved September 11 , 2015 . Jump up ^ `` Shailene Woodley Talks ' Divergent '
Movie Casting '' . Retrieved June 8 , 2013 . Jump up ^ `` Who Has ' Divergent ' Chemistry With Shailene Woodley ? '' . Retrieved June 8 , 2013 . Jump up ^ Kit ,
Borys . `` Jack Reynor Lands Starring Role in ' Transformers 4 ' '' . The Hollywood Reporter . Retrieved June 8 , 2013 .
</item 9>

<item 10>
The Divergent Series
They have been produced by Lucy Fisher , Pouya Shabazian , and Douglas Wick . The series star Shailene Woodley and Theo James as lead characters Beatrice Prior
( Tris ) and Tobias Eaton ( Four ) , respectively . The supporting cast includes Ansel Elgort , Zoë Kravitz , and Miles Teller . Kate Winslet played the main
antagonist in the first two films . The first film in the series was directed by Neil Burger , while the second and third films were directed by Robert
Schwentke . The Veronica Roth novels consist primarily of the trilogy ( ' Divergent ' , ' Insurgent ' , ' Allegiant ' ) . Development began in 2011 following
Summit 's acquisition of the film rights to the Divergent novel in partnership with production company Red Wagon Entertainment . The studios announced
production on the sequel following the first film 's strong performance in Thursday late - night screenings , where it grossed $4.9 million . They acquired film
rights to the Allegiant novel in December 2013 , deciding in April 2014 to split the third novel into a two - part film adaptation .
</item 10>
=== END ITEM id=728712eff07a7981 ===

=== ITEM id=45c671f7bf37a822 ===
Gold sentences and facts:
Sentence 0:  Although called a "city", Qionghai refers to a large land area in Hainan - an area which was once a county.
  Fact 0.0: Qionghai is called a city.
  Fact 0.1: Qionghai refers to a large land area in Hainan.
  Fact 0.2: The area of Qionghai in Hainan was once a county.
Sentence 1:  It has an area of 1692 km2 and in 2010, it had a population of 483,217.
  Fact 1.0: Qionghai has an area of 1692 km2.
  Fact 1.1: Qionghai had a population of 483,217 in 2010.
Sentence 2: Suining (; Sichuanese Pinyin: Xunin; Sichuanese pronunciation: ; ) is a prefecture-level city of eastern Sichuan province in Southwest China.
  Fact 2.0: Suining has the Sichuanese Pinyin Xunin.
  Fact 2.1: Suining is a prefecture-level city.
  Fact 2.2: Suining is in eastern Sichuan province.
  Fact 2.3: Sichuan province is in Southwest China.
Sentence 3:  In 2002, Suining had a population of 658,798.
  Fact 3.0: Suining had a population of 658,798 in 2002.

Retrieved items:
<item 1>
Longkou
Longkou (), formerly Huang County (), is a port city in northeastern Shandong province, China, facing the Bohai Sea to the north and the Laizhou Bay to the
west.

 Longkou, a county-level city, is administered by the prefecture-level city of Yantai.

 The total population of Longkou is 620,000.
</item 1>

<item 2>
Qinghe District, Tieling
Qinghe District () is a district of Tieling, Liaoning province, People's Republic of China.

 However, it is located closer to Kaiyuan City than it is to downtown Tieling, which lies 39 km to the southwest.
</item 2>

<item 3>
Qionghai
Qionghai () is one of the seven county-level cities of Hainan province, China.

 Although called a "city", Qionghai refers to a large land area in Hainan - an area which was once a county.

 Within this area is the main city, Qionghai City.

 It is located in the east of the island at the mouth of the Wanquan River, 86 km from the provincial capital of Haikou.

 It has an area of 1692 km2 and in 2010, it had a population of 483,217.
</item 3>

<item 4>
Pulandian District
Pulandian District () is one of the seven districts under the administration of Dalian, located in the south of Liaoning province, People's Republic of China.

 Its area is 2769.90 km² and its permanent population as of 2010 is 741,230.

 The district borders the prefecture-level city of Yingkou to the north.
</item 4>

<item 5>
Kaiyuan, Liaoning
Kaiyuan () is a county-level city in the northeast of Liaoning, People's Republic of China, bordering Jilin for a small section to the north.

 It is under the administration of Tieling City, the centre of which lies 33 km to the southwest.
</item 5>

<item 6>
Kunming Changshui International Airport
Kunming Changshui International Airport (IATA: KMG, ICAO: ZPPP) is the primary airport serving Kunming, the capital of Yunnan Province, China.

 The airport is located 24.5 km northeast of the city center in a graded mountainous area about 2100 m above sea level.

 The airport opened at 08:00 (UTC+8) on June 28, 2012, replacing the old Kunming Wujiaba International Airport, which will be demolished.

 As a gateway to Southeast and South Asia, Changshui Airport is a hub for China Eastern Airlines, Kunming Airlines, Lucky Air, Sichuan Airlines and Ruili
Airlines.
</item 6>

<item 7>
Wenling
Wenling (Wenling dialect: Uen-lin Zy ] ; ) is a coastal county-level city in the municipal region of Taizhou, in southeastern Zhejiang province, China.

 It borders Luqiao and Huangyan to the north, Yuhuan to the south, Yueqing to the west, looks out to the East China Sea to the east.

 Wenling locates on 28°22'N, 121°21'E, approximately 300 km south of Shanghai.
</item 7>

<item 8>
Kaiyuan West Railway Station
Kaiyuan West Railway Station is a railway station of Hada Passenger Railway and located in Liaoning, China
</item 8>

<item 9>
Fuzhoucheng
Fuzhou, also Fuzhoucheng () is a town under the administration of Wafangdian City, in southern Liaoning province, China.

 It lies at the intersection of China National Highway 202 and Liaoning Provincial Highway 313, 57 km north by road from Pulandian.

 Dahe Reservoir is located several kilometres to the east.

 There is a 74,132 acres (30,000 hectares) bird reserve nearby with species such as Swan goose and Hooded crane about 15 km southwest of the town.

 , it has 2 residential communities (社区) and 14 villages under its administration.
</item 9>

<item 10>
Jiangyin dialect
Jiangyin dialect (江阴话) is a Northern Wu Chinese dialect spoken in the city of Jiangyin in Jiangsu province.

 Jiangyin dialect is a member of the Wu Chinese Taihu Wu family of dialects, which means the inhabitants speak a dialect similar to that of nearby Wuxi,
Changzhou, Suzhou, and Shanghai.

 Jiangyin dialect itself is of the Piling variety, related to the Changzhou dialect.

 Jiangyin dialect has the highest degree of mutual intelligibility with the dialects of the closest neighboring cities of Changzhou and Wuxi but also has a
fairly large degree of mutual intelligibility with the dialects of nearby Suzhou and Shanghai.

 As one travels south towards Wuxi away from the urban center of Jiangyin, Jiangyin dialect gradually becomes more and more closer sounding to the Wuxi dialect.
</item 10>

<item 11>
2009 Hansol Korea Open – Doubles
Chuang Chia-jung and Hsieh Su-wei were the defending champion, but Hsieh chose not to participate that year.

 Chuang partnered with Yan Zi, but they lost in the semifinals against Chan Yung-jan and Abigail Spears.

Chan Yung-jan and Abigail Spears won in the final 6–3, 6–4 against Carly Gullickson and Nicole Kriz.
</item 11>

<item 12>
Entries describe Chinese and Korean places, people, and organizations: Pungdo is an inhabited Yellow Sea island in Ansan, South Korea. Liaoning locations
include Pulandian (2,770 km²; 741,230 people), Longkou (620,000), Kaiyuan, Qinghe District, Shuangta, Taiyang, Xingcheng, and Kaiyuan West station. Politicians
Du Zheheng (1910–75), Liaoning’s first governor
</item 12>

<item 13>
Ezhou
Ezhou () is a prefecture-level city in eastern Hubei Province, China.

 As of the 2010 census, the city had a population of 1,048,668, of which 668,727 lived in the core Echeng District.

 The Ezhou - Huanggang built-up ("or metro") area was home to 1,035,496 inhabitants from the Echeng and Huangzhou, Huanggang Districts.
</item 13>

<item 14>
New immigrants in Hong Kong
Immediately after the handover of Hong Kong back to Chinese rule, Hong Kong's Legislative Council passed an amendment to the Basic Law that would restrict
immigration to children born outside of Hong Kong that were born to Hong Kong residents.

 The constitutionality of this amendment came to be challenged in court, and in January 1999, the Court of Final Appeal ruled against the amendment.

 This ruling immediately granted up to 300,000 people in mainland China the right of abode in Hong Kong, and it was estimated that within the next ten years,
about 1.6 million people in mainland China would become eligible for right of abode in Hong Kong.
</item 14>

<item 15>
Suining
Suining (; Sichuanese Pinyin: Xunin; Sichuanese pronunciation: ; ) is a prefecture-level city of eastern Sichuan province in Southwest China.

 In 2002, Suining had a population of 658,798.
</item 15>

<item 16>
Dongtai
Dongtai () is a coastal county-level city under the administration of Yancheng, Jiangsu province, China.

 It has a population of roughly 1,170,000 estimated for 2007.

 Out of the total population, about 260,000 live in the Dongtai urban core, others are distributed in the 23 suburban towns and rural regions (Some famous towns
include Touzao, Anfeng, Qingdong, Sancang, Qianggang, Fu'an, Tangyang, etc.).

 With some Yellow Sea coast, it borders the prefecture-level cities of Nantong to the south and Taizhou to the west, and is the southernmost county-level
division of Yancheng.
</item 16>

<item 17>
Daying County
Daying County () is a county of Sichuan province, China, under the administration of Suining City and in the central part of the Sichuan Basin.

 In 2002, it had a population of 520,000 residing in an area of 703 km2 .

 Daying is remarkable for being the home of the "Chinese Dead Sea", a tourist attraction that is based on a salt lake with 9 times the salinity of the ocean and
which constitutes the largest indoor water park in China.

 The G42 Shanghai–Chengdu Expressway and Dazhou–Chengdu Railway (达成铁路) traverses east–west through the entire length of the county.
</item 17>

<item 18>
Xingcheng
Xingcheng (), former name Ningyuan (宁远), is a county-level city of southwest Liaoning province, China, with a population of approximately 140,000 urban
inhabitants, and is located on the Liaodong Bay, i.e. the northern coast of the Bohai Sea.

 Currently under the administration of Huludao City, the area is steeped in history, and contains one of the best preserved Ming Dynasty towns in China, as well
as functioning as a laidback summer resort.
</item 18>

<item 19>
Shuangta, Pulandian
Shuangta () is a town under the administration of Pulandian City in southern Liaoning province, China, located 58 km northeast of downtown Pulandian and about
120 km northeast of Dalian.

 , it has 9 villages under its administration.
</item 19>

<item 20>
Dujiangyan City
Dujiangyan () is a county-level city, a subdivision of Chengdu, the capital of Sichuan Province, People's Republic of China.

 Its north-west region forms a border with sourthern Ngawa Tibetan and Qiang Autonomous Prefecture.

 It has an area of 1208 km2 and had a population of 600,000 in 2003.
</item 20>
=== END ITEM id=45c671f7bf37a822 ===

=== ITEM id=353f42c7f51c129a ===
Gold sentences and facts:
Sentence 0: Hydrangea ( ; common names hydrangea or hortensia) is a genus of 70–75 species of flowering plants native to southern and eastern Asia (China, Japan, Korea, the Himalayas, and Indonesia) and the Americas.
  Fact 0.0: Hydrangea is a genus of flowering plants.
  Fact 0.1: Hydrangea's common names are hydrangea or hortensia.
  Fact 0.2: The Hydrangea genus has 70 to 75 species.
  Fact 0.3: Hydrangea plants are native to southern and eastern Asia.
  Fact 0.4: Hydrangea plants are native to China, Japan, Korea, the Himalayas, and Indonesia.
  Fact 0.5: Hydrangea plants are native to the Americas.
Sentence 1:  It contains, 13–18 species, but is best known for a single species, Jequirity ("A. precatorius").
  Fact 1.0: The subject of this sentence contains 13 to 18 species.
  Fact 1.1: The subject of this sentence is best known for a single species.
  Fact 1.2: That single species is Jequirity.
  Fact 1.3: Jequirity is also called A. precatorius.

Retrieved items:
<item 1>
Hydrangea serrata
Hydrangea serrata is a species of flowering plant in the family Hydrangeaceae, native to mountainous regions of Korea and Japan.

 Common names include mountain hydrangea and tea of heaven.

 Growing to 1.2 m tall and broad, it is a deciduous shrub with oval leaves and panicles of blue and pink flowers in summer and autumn (fall).

 It is widely cultivated as an attractive ornamental shrub throughout the world in areas with suitable climate and soil.
</item 1>

<item 2>
Hemigraphis
Hemigraphis is a genus of plants in the family Acanthaceae, consisting of about 30 species native to tropical Asia.

 "Hemigraphis" is sometimes included in the genus "Strobilanthes"
</item 2>

<item 3>
Deutzia ningpoensis
Deutzia ningpoensis is a shrub in the family Hydrangeaceae.

 The species is endemic to China.

 It grows to between 1 and 2.5 metres high and produces panicles of white flowers from May to July in its native range.
</item 3>

<item 4>
Deutzia silvestrii
Deutzia silvestrii is a plant species in the family Hydrangeaceae.
</item 4>

<item 5>
Hydrangea macrophylla
Hydrangea macrophylla is a species of flowering plant in the family Hydrangeaceae, native to Japan.

 It is a deciduous shrub growing to 2 m tall by 2.5 m broad with large heads of pink or blue flowers in summer and autumn.

 Common names include bigleaf hydrangea, French hydrangea, lacecap hydrangea, mophead hydrangea, penny mac and hortensia.

 It is widely cultivated in many parts of the world in many climates.

 It is not to be confused with "H. aspera" 'Macrophylla'.
</item 5>

<item 6>
Eryngium
Eryngium is a genus of flowering plants in the family Apiaceae.

 There are about 250 species.

 The genus has a cosmopolitan distribution, with the center of diversity in South America.

 Common names include eryngo and amethyst sea holly (though the genus is not related to the true hollies, "Ilex").
</item 6>

<item 7>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 7>

<item 8>
Duranta
Duranta is a genus of flowering plants in the verbena family, Verbenaceae.

 It contains 17 species of shrubs and small trees that are native from southern Florida to Mexico and South America.

 They are commonly cultivated as hedges and ornamental plants.
</item 8>

<item 9>
Hydrangea paniculata
Hydrangea paniculata, the panicled hydrangea, is a species of flowering plant in the family Hydrangeaceae native to southern and eastern China, Korea, Japan and
Russia (Sakhalin).

 It was first formally described by Philipp Franz von Siebold in 1829.

 It is a deciduous shrub or small tree, 1 - tall by 2.5 m broad, growing in sparse forests or thickets in valleys or on mountain slopes.
</item 9>

<item 10>
Ardisia
Ardisia (coralberry or marlberry) is a genus of flowering plants in the family Primulaceae.

 It was in the former Myrsinaceae family now recognised as the myrsine sub-family Myrsinoideae.

 They are distributed in the Americas, Asia, Australia, and the Pacific Islands, mainly in the tropics.

 There are 400 to 500 species.
</item 10>

<item 11>
Aubrieta
Aubrieta (commonly known as Aubretia) is a genus of about 12 species of flowering plants in the cabbage family Brassicaceae.

 The genus is named after Claude Aubriet, a French flower-painter.

 It originates from southern Europe east to central Asia but is now a common garden escape throughout Europe.

 It is a low, spreading plant, hardy, evergreen and perennial, with small violet, pink or white flowers, and inhabits rocks and banks.

 It prefers light, well-drained soil, is tolerant of a wide pH range, and can grow in partial shade or full sun.
</item 11>

<item 12>
Abrus
Abrus is a genus of flowering plants in the pea family, Fabaceae and the only genus found in the tribe Abreae.

 It contains, 13–18 species, but is best known for a single species, Jequirity ("A. precatorius").

 The highly toxic seeds of that species are used to make jewellery.
</item 12>

<item 13>
Broussaisia
Broussaisia arguta, the kanawao, is a species of perennial flowering plant in the "Hydrangea" family, Hydrangeaceae, that is endemic to Hawaiʻ i.

 It is the only species in the monotypic genus Broussaisia.
</item 13>

<item 14>
Huernia
The genus Huernia (family Apocynaceae, subfamily Asclepiadoideae) consists of stem succulents from Eastern and Southern Africa, first described as a genus in
1810.

 The flowers are five-lobed, usually somewhat more funnel- or bell-shaped than in the closely related genus "Stapelia", and often striped vividly in contrasting
colours or tones, some glossy, others matt and wrinkled depending on the species concerned.

 To pollinate, the flowers attract flies by emitting a scent similar to that of carrion.

 The genus is considered close to the genera "Stapelia" and "Hoodia".

 The name is in honour of Justin Heurnius (1587–1652) a Dutch missionary who is reputed to have been the first collector of South African Cape plants.

 His name was actually mis-spelt by the collector.
</item 14>

<item 15>
Hydrangea heteromalla
Hydrangea heteromalla is a species of "Hydrangea" flower, native to the Himalayas and China.

 Average height is 10'-15' with inflorescences that are 5"-8" across and bloom May-June,full flowering only occurs in full sun.Is a very adaptable plant that is
hardy to USDA zones (4)5-7.

 This plant is seldom seen in American gardens although there is nice specimen at the Hillier Arboretum.
</item 15>

<item 16>
Strobilanthes
Strobilanthes is a genus of about 350 species of flowering plants in the family Acanthaceae, mostly native to tropical Asia and Madagascar, but with a few
species extending north into temperate regions of Asia.

 Many species are cultivated for their 2-lipped, hooded flowers in shades of blue, pink, white and purple.

 Most are frost-tender and require protection in frost-prone areas.
</item 16>

<item 17>
Hydrangea quercifolia
Hydrangea quercifolia, commonly known by its translation oakleaf hydrangea or oak-leaved hydrangea, is a species of flowering plant native to the Southeastern
United States, in woodland habitats from North Carolina west to Tennessee, and south to Florida and Louisiana.

 A deciduous shrub with white showy flower heads, it is a commonly grown garden plant.

 Numerous cultivars are available commercially.
</item 17>

<item 18>
Abrus canescens
Abrus canescens is a species of flowering plant belonging to the legume family, native to Africa.

 It is considered almost extinct.
</item 18>

<item 19>
Hydrangea
Hydrangea ( ; common names hydrangea or hortensia) is a genus of 70–75 species of flowering plants native to southern and eastern Asia (China, Japan, Korea, the
Himalayas, and Indonesia) and the Americas.

 By far the greatest species diversity is in eastern Asia, notably China, Japan, and Korea.

 Most are shrubs 1 to 3 meters tall, but some are small trees, and others lianas reaching up to 30 m by climbing up trees.

 They can be either deciduous or evergreen, though the widely cultivated temperate species are all deciduous.
</item 19>

<item 20>
Hydrangea arborescens
Hydrangea arborescens, commonly known as smooth hydrangea, wild hydrangea, or sevenbark, is a species of flowering plant in the family Hydrangeaceae.

 It is a small- to medium-sized, deciduous shrub up to 3 m tall that is native to the eastern United States.
</item 20>
=== END ITEM id=353f42c7f51c129a ===
