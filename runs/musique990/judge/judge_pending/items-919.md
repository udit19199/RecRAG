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

This file has 2 items.

=== ITEM id=53e21da4d26e1e8f ===
Gold sentences and facts:
Sentence 0: The Martin Marietta Corporation was an American company founded in 1961 through the merger of Glenn L. Martin Company and American Marietta Corporation. The combined company became a leader in chemicals, aerospace, and electronics. In 1995, it merged with Lockheed Corporation to form Lockheed Martin.
  Fact 0.0: The Martin Marietta Corporation was an American company founded in 1961.
  Fact 0.1: The Martin Marietta Corporation was founded through the merger of Glenn L. Martin Company and American Marietta Corporation.
  Fact 0.2: The combined Martin Marietta company became a leader in chemicals, aerospace, and electronics.
  Fact 0.3: In 1995, Martin Marietta merged with Lockheed Corporation to form Lockheed Martin.
Sentence 1: The Martin BM was a 1930s American torpedo bomber built by the Glenn L. Martin Company for the United States Navy.
  Fact 1.0: The Martin BM was a 1930s American torpedo bomber.
  Fact 1.1: The Martin BM was built by the Glenn L. Martin Company.
  Fact 1.2: The Martin BM was built for the United States Navy.

Retrieved items:
<item 1>
Sony Music
In 1986, CBS sold its music publishing arm, CBS Songs, to Stephen Swid, Martin Bandier, and Charles Koppelman for $125 million making it the foundation of their
SBK Entertainment.
</item 1>

<item 2>
Fisher Brothers
Fisher Brothers is a real estate firm in New York City. It was formed by Martin Fisher in 1915, soon joined by his brothers Larry (born 1907), and Zachary (born
1910). The Fisher family has substantial real estate holdings in New York City and elsewhere and are considered one of the "royal families" of New York real
estate, alongside such clans as the Dursts, Roses, Rudins, and Tishmans. The family's fortune was estimated at $800 million in 1988.
</item 2>

<item 3>
Henry Ford
Although Ford did not invent the automobile or the assembly line, he developed and manufactured the first automobile that many middle-class Americans could
afford. In doing so, Ford converted the automobile from an expensive curiosity into a practical conveyance that would profoundly impact the landscape of the
20th century. His introduction of the Model T automobile revolutionized transportation and American industry. As the owner of the Ford Motor Company, he became
one of the richest and best-known people in the world. He is credited with "Fordism": mass production of inexpensive goods coupled with high wages for workers.
Ford had a global vision, with consumerism as the key to peace. His intense commitment to systematically lowering costs resulted in many technical and business
innovations, including a franchise system that put dealerships throughout most of North America and in major cities on six continents. Ford left most of his
vast wealth to the Ford Foundation and arranged for his family to control the company permanently.
</item 3>

<item 4>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 4>

<item 5>
Automeccanica
In 1988 it acquired its former "father" company, "Autokinitoviomihania Ellados" and the latter's factory in Thiva. Automeccanica went out of the
car-construction business in 1995.
</item 5>

<item 6>
Sony Music
In 1929, ARC was founded through a merger of several smaller record companies, which, ultimately, transformed into one enterprise known as SME. In the depths of
the Great Depression, the Columbia Phonograph Company (founded in 1888) in the U.S. (including its Okeh Records subsidiary) was acquired by ARC in 1934.
</item 6>

<item 7>
Stoddard-Hamilton Glasair III
The Stoddard-Hamilton Glasair III is an American two-seat dual-control monoplane designed and built by Stoddard-Hamilton Aircraft of Arlington, Washington as an
addition to the Glasair range of aircraft for amateur construction. Glasair I, II and III assets were purchased by Advanced Aero Components in September, 2017.
</item 7>

<item 8>
Miller Brewing Company
The Miller Brewing Company is an American beer brewing company headquartered in Milwaukee, Wisconsin. The company has brewing facilities in Albany, Georgia;
Chippewa Falls, Wisconsin; Fort Worth, Texas; Irwindale, California; Milwaukee, Wisconsin; and Trenton, Ohio. On July 1, 2008, SABMiller formed MillerCoors, a
joint venture with rival Molson Coors to consolidate the production and distribution of its products in the United States, with each parent company's corporate
operations and international operations to remain separate and independent of the joint venture.
</item 8>

<item 9>
Harley-Davidson
In 1981, AMF sold the company to a group of 13 investors led by Vaughn Beals and Willie G. Davidson for $80 million. Inventory was strictly controlled using the
just - in - time system.
</item 9>

<item 10>
Abraham & Straus
BULLET::::- 1900's - Federated Department Stores, Inc. was formed in 1900 as a holding company by several family-owned department stores, including Abraham &
Straus, F&R Lazarus & Co. (along with its Cincinnati-based subsidiary, Shillito's), and Filene's of Boston. Corporate offices established in Columbus, Ohio,
later moved to Cincinnati. In 1992, Federated Department Stores merges with Allied Stores Corporation. The A&S and Jordan Marsh divisions were consolidated,
forming the A&S/Jordan Marsh division, headquartered in Brooklyn, NY. Early in the new year, Macy's files for bankruptcy protection under Chapter 11. In 1994
the Federated Department Stores acquired the now bankrupt R.H. Macy & Company and combines Macy's, headquartered in New York City, with A&S/Jordan Marsh. In
1995, the name Abraham & Straus is dropped in favor of the more widely known name Macy's, and Macy's East is formed. Other A&S locations were converted to
Stern's.
</item 10>

<item 11>
Packard Automotive Plant
The Packard plant was opened in 1903 and at the time was considered the most modern automobile manufacturing facility in the world, with skilled craftsmen
involved in over eighty trades. The factory complex closed in 1958, though other businesses operated on the premises or used it for storage until the late
1990s.
</item 11>

<item 12>
Lincoln Town Car
Lincoln Town Car Overview Manufacturer The Lincoln Motor Company (Ford Motor Company) Production 1980 -- 2011 Model years 1981 -- 2011 Body and chassis Class
Full - size luxury car (F) Layout FR layout Platform Ford Panther platform Related Mercury Grand Marquis Ford Crown Victoria Chronology Predecessor Lincoln
Continental (1980) Successor Lincoln MKS (full - size sedan) Lincoln Continental (2017)
</item 12>

<item 13>
Michael Waltrip Racing
Michael Waltrip Racing Holdings LLC, doing business as Michael Waltrip Racing ("MWR"), was an American professional stock car racing team that last competed
full-time in the NASCAR Sprint Cup Series. The company was as a 50–50 partnership between Robert Kauffman, the founder and managing partner of Fortress
Investment Group, and two-time Daytona 500 winner Michael Waltrip, who first established the team in 1996 in the Busch Series (now Xfinity Series). The team was
the first full-time three-car team to field Toyota Camrys when Toyota entered the Sprint Cup racing fold in 2007, before being joined by Joe Gibbs Racing in
2008. MWR was also the last original Toyota team in the Sprint Cup Series to still be in operation, as Bill Davis Racing and Red Bull Racing Team have both
ceased operations.
</item 13>

<item 14>
3M
The 3M Company, formerly known as the Minnesota Mining and Manufacturing Company is an American multinational conglomerate corporation operating in the fields
of industry, worker safety, health care, and consumer goods. The company produces a variety of products, including adhesives, abrasives, laminates, passive fire
protection, personal protective equipment, window films, paint protection films, dental and orthodontic products, electrical & electronic connecting and
insulating materials, medical products, car-care products, electronic circuits, healthcare software and optical films. It is based in Maplewood, Minnesota, a
suburb of St. Paul.
</item 14>

<item 15>
Commer
Commer was a British manufacturer of commercial vehicles from 1905 until 1979. Commer vehicles included car-derived vans, light vans, medium to heavy commercial
trucks, military vehicles and buses. The company also designed and built some of its own diesel engines for its heavy commercial vehicles.
</item 15>

<item 16>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 16>

<item 17>
British Aerospace
The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States
(US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
</item 17>

<item 18>
Martin BM
The Martin BM was a 1930s American torpedo bomber built by the Glenn L. Martin Company for the United States Navy.
</item 18>

<item 19>
Ensign Manufacturing Company
Ensign Manufacturing Company, founded as Ensign Car Works in 1872, was a railroad car manufacturing company based in Huntington, West Virginia. In the 1880s and
1890s Ensign's production of wood freight cars made the company one of the three largest sawmill operators in Cabell County. In 1899, Ensign and twelve other
companies were merged to form American Car and Foundry Company.
</item 19>

<item 20>
General Electric
GE's history of working with turbines in the power-generation field gave them the engineering know-how to move into the new field of aircraft
turbosuperchargers.[citation needed] Led by Sanford Alexander Moss, GE introduced the first superchargers during World War I, and continued to develop them
during the Interwar period. Superchargers became indispensable in the years immediately prior to World War II, and GE was the world leader in exhaust-driven
supercharging when the war started. This experience, in turn, made GE a natural selection to develop the Whittle W.1 jet engine that was demonstrated in the
United States in 1941. GE ranked ninth among United States corporations in the value of wartime production contracts. Although their early work with Whittle's
designs was later handed to Allison Engine Company, GE Aviation emerged as one of the world's largest engine manufacturers, second only to the British company,
Rolls-Royce plc.
</item 20>

<item 21>
Boeing South Carolina
Boeing South Carolina (previously Boeing Charleston) is an assembly site for Boeing's Commercial Airplanes division, located in North Charleston, South
Carolina. The site is the major manufacturing, assembly and delivery site for Boeing commercial aircraft in the eastern United States and is one of the largest
employment centers in the state. The site currently serves as one of two final assembly and delivery points for the Boeing 787 Dreamliner. The site has seen
rapid investment and growth since Boeing made a number of purchases in 2008 and 2009 from its former suppliers Vought and Global Aeronautica who had factories
there. The Boeing South Carolina Delivery Center, a 57,920 - square - foot (5,381 m) facility, opened on Nov. 12, 2011, and delivers South Carolina - built 787s
to customers from around the world. As of September 28, 2017 the site employs 6,943 workers and contractors
</item 21>

<item 22>
Elmer George
Elmer George was married to Mari Hulman George, daughter of Tony Hulman, owner of the Indianapolis Motor Speedway. Elmer and Mari had three daughters and one
son, Tony George, founder of the Indy Racing League, and Ex-CEO of the Indianapolis Motor Speedway. Elmer had two children from a previous marriage, Joseph F.
George and Carolyn Coffey.
</item 22>

<item 23>
Bristol Commercial Vehicles
Bristol Commercial Vehicles was a vehicle manufacturer located in Bristol, England. Most production was of buses but trucks and railbus chassis were also built.
</item 23>

<item 24>
Samcor
Ford South Africa was based in Port Elizabeth (now part of the Eastern Cape province) and had been operating since 1923. In the early 1980s, it had both a
vehicle assembly plant and an engine plant in Struandale, together with an older assembly plant in Neave. After the merger with Sigma and the formation of
Samcor, the engine plant continued to be operated by Samcor and in 2015 is still operating under Ford ownership. Both the assembly plants were closed and all
vehicle production transferred to Samcor's Silverton Assembly Plant in Pretoria. The Struandale assembly plant was subsequently sold to Delta Motor Corporation
(General Motors).
</item 24>

<item 25>
Bristol 406
The Bristol 406 was a luxury car produced between 1958 and 1961 by British manufacturer Bristol Aeroplane Co. Their cars were constructed to very high
engineering standards and were intended to be long-lasting to justify their very high price. Buyers might arrange considerable changes to the specification of
their own particular vehicle. Bristol Aeroplane's car division later became Bristol Cars.
</item 25>

<item 26>
EMD E6
The EMD E6 was a , A1A-A1A, passenger train locomotive manufactured by Electro-Motive Corporation, and its corporate successor, General Motors Electro-Motive
Division, of La Grange, Illinois. The cab version, E6A, was manufactured from November 1939 to September 1942; 91 were produced. The booster version, E6B, was
manufactured from April 1940 to February 1942; 26 were produced. The was achieved by putting two , 12-cylinder, model 567 engines in the engine compartment.
Each engine drove its own electrical generator to power the traction motors. The E6 was the seventh model in a long line of passenger diesels of similar design
known as EMD E-units.
</item 26>

<item 27>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 27>

<item 28>
Northrop Corporation
Northrop Corporation was a leading United States aircraft manufacturer from its formation in 1939 until its 1994 merger with Grumman to form Northrop Grumman.
The company is known for its development of the flying wing design, most successfully the B-2 Spirit stealth bomber.
</item 28>

<item 29>
AMC Gremlin
The AMC Gremlin (also American Motors Gremlin) is an American subcompact automobile introduced in 1970, manufactured and marketed in a single, two-door body
style in America (1970-1978) by American Motors Corporation (AMC) — as well as in Mexico (1974-1978) by AMC's Vehículos Automotores Mexicanos (VAM) subsidiary.
</item 29>

<item 30>
Seattle
Seattle remained the corporate headquarters of Boeing until 2001, when the company separated its headquarters from its major production facilities; the
headquarters were moved to Chicago. The Seattle area is still home to Boeing's Renton narrow-body plant (where the 707, 720, 727, and 757 were assembled, and
the 737 is assembled today) and Everett wide-body plant (assembly plant for the 747, 767, 777, and 787). The company's credit union for employees, BECU, remains
based in the Seattle area, though it is now open to all residents of Washington.
</item 30>

<item 31>
Bristol 403
The Bristol 403 is a luxury car which was produced from 1953 to 1955 by British manufacturer Bristol Aeroplane Co. (whose car division later became Bristol
Cars). The 403 was the third of the eventual five series of Bristols powered by the BMW-derived pushrod straight-six engine. It replaced the Bristol 401 and 402
in 1953 and continued in production for two years.
</item 31>

<item 32>
Goodrich Corporation
The Goodrich Corporation, formerly the B.F. Goodrich Company, was an American aerospace manufacturing company based in Charlotte, North Carolina. Founded in
Akron, Ohio in 1870 as Goodrich, Tew & Co. by Dr. Benjamin Franklin Goodrich. The company name was changed to the ``B.F. Goodrich Company ''in 1880, to
BFGoodrich in the 1980s, and to`` Goodrich Corporation'' in 2001.
</item 32>

<item 33>
Lion (automobile)
The Lion was an automobile built in Adrian, Michigan, United States, by the Lion Motor Car Company from 1909-12. The Lion had a four-cylinder 40 hp engine, and
was available in at least three body types. The 1912 model cost $1,600 and came equipped with internal expanding brakes with drums of diameter. A fire in 1912
destroyed 150 cars in the factory, and the company never recovered and closed. Only two examples remain; one in a museum in Adrian, Michigan and another in
Australia.
</item 33>

<item 34>
Unisys
Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen
from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united",
"information" and "systems".
</item 34>

<item 35>
Litton Industries
Litton Industries was a large defense contractor in the United States named after inventor Charles Litton, Sr., bought by the Northrop Grumman Corporation in
2001.
</item 35>

<item 36>
BMW
BMW cars have been officially sold in the United States since 1956 and manufactured in the United States since 1994. The first BMW dealership in the United
States opened in 1975. In 2016, BMW was the twelfth highest selling brand in the United States.
</item 36>

<item 37>
Sony Music
In 2004, SME and Bertelsmann Music Group merged as Sony BMG Music Entertainment. When Sony acquired BMG's half of the conglomerate in 2008, Sony BMG reverted to
the SME name. The buyout led to the dissolution of BMG, which then relaunched as BMG Rights Management. Out of the "Big Three" record companies, with Universal
Music Group being the largest and Warner Music Group, SME is middle-sized.
</item 37>

<item 38>
LMV
LMV (Lidköping Mekaniska Verkstad) was a mechanical workshop in Lidköping, Sweden. They had plans for automobile production and in 1923 a prototype had been
made. The design was by Åke W Eklund. The car was impressive with its low weight (475 kg) and details well suited for the bad Swedish roads of the time. The car
was powered by a French four-cylinder CIMA engine with a Cozette carburettor. The car proved to be reliable, strong and with high acceleration. The plan was to
have various sub-contractors making the parts for the car and then having the parts assembled at the LMV plant. Via SKF Assar Gabrielsson, later founder of
Volvo, had many contacts with LMV, and it is possible that it was from LMV he got the idea to use several subcontractors.
</item 38>

<item 39>
Sony Music
ARC was acquired in 1938 by the Columbia Broadcasting System (CBS, which, in turn, had been formed by the Columbia Phonograph Company, but then sold off). ARC
was renamed Columbia Recording Corporation. The Columbia Phonograph Company had international subsidiaries and affiliates such as the Columbia Graphophone
Company in the United Kingdom, but they were sold off prior to CBS acquiring American Columbia. RCA Victor Records executive Ted Wallerstein convinced CBS head
William S. Paley to buy ARC and Paley made Wallerstein head of the newly acquired record company. The renamed company made Columbia its flagship label with Okeh
its subsidiary label while deemphasizing ARC's other labels. This allowed ARC's leased labels Brunswick Records and Vocalion Records to revert to former owner
Warner Bros. which sold the labels to Decca Records. Columbia kept the Brunswick catalogue recorded from December 1931 onward which was reissued on the Columbia
label as well as the Vocalion label material from the same time period which was reissued on the Okeh label.
</item 39>

<item 40>
Hale & Kilburn
The Hale & Kilburn company of Philadelphia was a furniture manufacturing company founded by Henry S. Hale and Cheney Kilburn. The Hale & Kilburn company's
primary business was the production of railroad car seats for the greatly expanding American railroad companies. The Hale & Kilburn company was sold to J.P.
Morgan & Co. in 1911 for $9 million.
</item 40>

<item 41>
Automeccanica
Automeccanica was a Greek automobile producing company. Founded in 1979, it was one of the companies that produced the "passenger-utility" type of vehicle
popular in Greece at the time for tax categorization reasons. Its creators were former executives of "Autokinitoviomihania Ellados" (meaning 'Greek Car
Industry') a company founded in 1975 to also produce vehicles of this type – it assembled Italian Fissore models based on Fiat products, as well as other Fiat
models and variants. Automeccanica followed a different path, building the "Zebra" model, a passenger-utility car based on the "Daihatsu Charade", as well as
assembling the "Charade" itself. In 1985, when the law favoring the "Zebra"-type vehicles changed, Automeccanica stopped its production (after about 2,000 units
had been built) and started licence production of the Soviet Lada Niva model, while it developed its own cabrio-version of the car.
</item 41>

<item 42>
Holsman Automobile Company
The Holsman Automobile Company was an early United States automobile manufacturer in Chicago, Illinois, between 1901 and 1910. Founded by Henry K. Holsman, the
company produced a high wheeler automobile.
</item 42>

<item 43>
Martin Marietta
The Martin Marietta Corporation was an American company founded in 1961 through the merger of Glenn L. Martin Company and American Marietta Corporation. The
combined company became a leader in chemicals, aerospace, and electronics. In 1995, it merged with Lockheed Corporation to form Lockheed Martin.
</item 43>

<item 44>
Ford Motor Company Edgewater Assembly Plant
The Ford Motor Company Edgewater Assembly Plant was located in Edgewater, Bergen County, New Jersey, United States. The factory began operations in 1930 and was
closed in 1955, having been replaced by the Mahwah Assembly plant. The building was built in 1929 and added to the National Register of Historic Places on
September 15, 1983, located at 309 River Road. The building was torn down in 2006 and replaced with a residential development.
</item 44>

<item 45>
Wipac
Wipac is a British automotive engineering company based in Buckingham. The company resulted from a merger in 1941 of the British subsidiary of the American
Witherbee Igniter Company (Wico) and British spark plug manufacturer Pacy to become the Wico-Pacy in Bletchley before eventually becoming the Wipac brand which
became well known in the UK for car and motorbike accessories including driving lamps and windscreen wiper blades. Wipac moved to Buckingham in 1959 with 500
employees.
</item 45>

<item 46>
Janesville Assembly Plant
Janesville Assembly Plant is a former automobile factory owned by General Motors located in Janesville, Wisconsin. Opened in 1919, it was the oldest operating
GM plant when it was largely idled in December 2008, and ceased all remaining production on April 23, 2009. The demolition of the plant began in April 2018.
</item 46>

<item 47>
Adtranz
The company was created in 1996 in the merger of Daimler-Benz's and ABB's rail equipment manufacturing facilities. In 1999 DaimlerChrysler (now Daimler AG)
bought ABB's shares and changed its official name to "DaimlerChrysler Rail Systems". Bombardier Transportation acquired the company in 2001, at which time
Adtranz was the world's second largest manufacturer of such equipment. The acquisition significantly increased the size of Bombardier's rail industry holdings
making Bombardier the largest rail equipment manufacturer in the world.
</item 47>

<item 48>
Brunswick Boat Group
The Brunswick Boat Group, headquartered in Knoxville, Tennessee, United States, is the largest maker of pleasure boats in the world. The company's net sales
were US$1.7 billion in 2008, and US$1.0 billion in 2012. The Boat Group makes Sea Ray, Bayliner and Meridian pleasure boats; Boston Whaler offshore fishing
boats; and Crestliner, Cypress Cay, Harris (formerly FloteBote), Lowe, Lund, Princecraft fishing, deck and pontoon boats. Brunswick is one of the largest boat
makers by units in Europe, with Quicksilver, Uttern and Valiant boat brands. In New Zealand, Brunswick also owns the Rayglass boat brand. Brunswick markets its
specialty boats through Brunswick Commercial and Government Products. Attwood and Kellogg boat parts and accessories, once a part of the group, are now a part
of the Mercury Marine group.
</item 48>

<item 49>
White Motor Company
The White Motor Company was an American automobile, truck, bus and agricultural tractor manufacturer from 1900 until 1980. The company also produced bicycles,
roller skates, automatic lathes, and sewing machines. Before World War II, the company was based in Cleveland, Ohio. White Diesel Engine Division in
Springfield, Ohio, manufactured diesel engine generators, which powered U.S. military equipment and infrastructure, namely Army Nike and Air Force Bomarc launch
complexes, and other guided missile installations and proving grounds, sections of SAGE and DEW Line stations, radars, combat direction centers and other ground
facilities of the U.S. aerospace defense ring, such as the Texas Towers.
</item 49>

<item 50>
Pontiac Bonneville Special
The Pontiac Bonneville Special is a purpose-built concept car unveiled at the General Motors Motorama in 1954, the first 2-seater sports car Pontiac had ever
produced. Conceived by renowned designer Harley J. Earl and hand built by Homer C. LaGassey Jr. and Paul Gilland, the "Special" is a grand touring sport coupé
that incorporated innovative styling like a Plexiglas canopy with gull-wing windows on a sleek fiberglass body. The name "Bonneville" was meant to convey high
performance, inspired by a trip Earl had taken to Bonneville Salt Flats in Utah to observe speed trials there. It was the first GM vehicle to carry the name,
subsequently given to the Division's full-size performance car, the Bonneville, which carried it for 47 years.
</item 50>
=== END ITEM id=53e21da4d26e1e8f ===

=== ITEM id=c6999f6e0badc587 ===
Gold sentences and facts:
Sentence 0: In 2015, Roddick played for the Austin Aces in World Team Tennis. This was his eighth season in World Team Tennis and the fifth team for which he has played. He was also the 2015 Champion of the QQQ Champions Series; a feat that he repeated again in 2017.
  Fact 0.0: In 2015, Roddick played for the Austin Aces in World Team Tennis.
  Fact 0.1: The 2015 World Team Tennis season was Roddick's eighth season in World Team Tennis.
  Fact 0.2: The Austin Aces were the fifth team for which Roddick has played in World Team Tennis.
  Fact 0.3: Roddick was the 2015 Champion of the QQQ Champions Series.
  Fact 0.4: Roddick repeated the QQQ Champions Series title in 2017.
Sentence 1: The accompanying music video for "Suga Mama" was released to British music channels in April 2007. It was shot in black-and-white and was co-directed by Melina Matsoukas alongside Knowles for the B'Day Anthology Video Album, which was released the same month; "Suga Mama" was one of eight videos shot in two weeks for the video album. It begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar. She gets up and begins to pole dance. The remainder of the video presents Knowles dancing on top of a sugar cube, dancing with backing dancers whose faces are partially concealed, lying in a circle of light, and riding a mechanical bull. Knowles said she is meant to "slowly become a woman" during the video, adding "Well, a sexier woman – I'm always a woman."Knowles rehearsed the pole dancing using two ballet bars, which was when it was decided to add a pole above her head to form an arc. Though she is from Texas, she had never previously been on mechanical bull. There were no problems during warm-ups, but the man operating the bull during the video shoot programmed it to go faster, causing Knowles to fall off when she tried to perform tricks such as lifting up her foot, leaning back and turning around. To minimize the time Knowles spent on the bull, the director shot the sequence at twelve frames per second (see frame rate) and Knowles sang twice as quickly, but it wasn't until 4:00 am that they completed work.
  Fact 1.0: The music video for 'Suga Mama' was released to British music channels in April 2007.
  Fact 1.1: The music video for 'Suga Mama' was shot in black-and-white.
  Fact 1.2: The music video for 'Suga Mama' was co-directed by Melina Matsoukas alongside Knowles.
  Fact 1.3: The music video was made for the B'Day Anthology Video Album, which was released in April 2007.
  Fact 1.4: 'Suga Mama' was one of eight videos shot in two weeks for the B'Day Anthology Video Album.
  Fact 1.5: The video begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar.
  Fact 1.6: Knowles gets up and begins to pole dance.
  Fact 1.7: The remainder of the video presents Knowles dancing on top of a sugar cube.
  Fact 1.8: The remainder of the video presents Knowles dancing with backing dancers whose faces are partially concealed.
  Fact 1.9: The remainder of the video presents Knowles lying in a circle of light.
  Fact 1.10: The remainder of the video presents Knowles riding a mechanical bull.
  Fact 1.11: Knowles said she is meant to 'slowly become a woman' during the video.
  Fact 1.12: Knowles added, 'Well, a sexier woman – I'm always a woman.'
  Fact 1.13: Knowles rehearsed the pole dancing using two ballet bars.
  Fact 1.14: It was decided to add a pole above her head to form an arc during the rehearsal.
  Fact 1.15: Knowles is from Texas.
  Fact 1.16: Knowles had never previously been on a mechanical bull.
  Fact 1.17: There were no problems during warm-ups.
  Fact 1.18: The man operating the bull during the video shoot programmed it to go faster.
  Fact 1.19: Knowles fell off the bull when she tried to perform tricks such as lifting up her foot, leaning back and turning around.
  Fact 1.20: To minimize the time Knowles spent on the bull, the director shot the sequence at twelve frames per second.
  Fact 1.21: Knowles sang twice as quickly to minimize the time she spent on the bull.
  Fact 1.22: The work on the video was not completed until 4:00 am.
Sentence 2: The recorded history of Austin, Texas, began in the 1830s when Anglo - American settlers arrived in Central Texas. In 1837 settlers founded the village of Waterloo on the banks of the Colorado River, the first permanent settlement in the area. By 1839, Waterloo would adopt the name Austin and become the capital of the Republic of Texas.
  Fact 2.0: The recorded history of Austin, Texas, began in the 1830s when Anglo-American settlers arrived in Central Texas.
  Fact 2.1: In 1837, settlers founded the village of Waterloo on the banks of the Colorado River.
  Fact 2.2: Waterloo was the first permanent settlement in the area.
  Fact 2.3: By 1839, Waterloo adopted the name Austin.
  Fact 2.4: By 1839, Austin became the capital of the Republic of Texas.
Sentence 3: Andy Roddick beat Tomáš Berdych 7–5, 6–4 to win his first Masters 1000 event since 2006. It was his second title at the Sony Ericsson Open and his second title of 2010.
  Fact 3.0: Andy Roddick beat Tomáš Berdych 7–5, 6–4 to win his first Masters 1000 event since 2006.
  Fact 3.1: The Masters 1000 event was Roddick's second title at the Sony Ericsson Open.
  Fact 3.2: The Masters 1000 event was Roddick's second title of 2010.

Retrieved items:
<item 1>
1980 Wimbledon Championships – Men's singles final
The 1980 Wimbledon Men's Singles final was the championship tennis match of the Men's Singles tournament at the 1980 Wimbledon Championships. In the final,
Björn Borg defeated John McEnroe 1 -- 6, 7 -- 5, 6 -- 3, 6 -- 7, 8 -- 6 to win the match. It was regarded at the time as the greatest match ever played. It
would be another 28 years before the 2008 Wimbledon men's singles final between Roger Federer and Rafael Nadal would rival the match as the greatest ever
played.
</item 1>

<item 2>
2018 French Open – Men's Singles
Men's Singles 2018 French Open Champion Rafael Nadal Runner - up Dominic Thiem Final score 6 -- 4, 6 -- 3, 6 -- 2 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events
Singles men women boys girls Doubles men women mixed boys girls Legends − 45 45 + women WC Singles men women WC Doubles men women ← 2017 French Open 2019 →
</item 2>

<item 3>
Nolensville, Tennessee
Nolensville is a town in Williamson County, Tennessee. The population was 5,861 at the 2010 census. It was established in 1797 by William Nolen, a veteran of
the American Revolutionary War. Located in Middle Tennessee, it is about 22 miles southeast of Nashville, Tennessee. The town was re-incorporated in 1996.
</item 3>

<item 4>
Oklahoma
Oklahoma (/ ˌoʊkləˈhoʊmə / (listen); Pawnee: Uukuhuúwa, Cayuga: Gahnawiyoˀgeh) is a state in the South Central region of the United States. It is the 20th-most
extensive and the 28th-most populous of the 50 United States. The state's name is derived from the Choctaw words okla and humma, meaning ``red people. ''It is
also known informally by its nickname,`` The Sooner State,'' in reference to the non-Native settlers who staked their claims on land before the official opening
date and the Indian Appropriations Act of 1889, which dramatically increased European - American settlement in the Indian Territory. Oklahoma Territory and
Indian Territory were merged and Indian was dropped from the name. On November 16, 1907, Oklahoma became the 46th state to enter the union. Its residents are
known as Oklahomans, or informally as Okies, and its capital and largest city is Oklahoma City.
</item 4>

<item 5>
2012 US Open – Men's singles final
The 2012 US Open Men's Singles final was the championship tennis match of the Men's Singles tournament at the 2012 US Open. In the final, Andy Murray defeated
defending champion Novak Djokovic 7 -- 6, 7 -- 5, 2 -- 6, 3 -- 6, 6 -- 2 to win the match. It was the equal - longest US Open men's final in history, lasting 4
hours and 54 minutes (equalling the 1988 US Open final played by Ivan Lendl and Mats Wilander), and the equal second - longest men's final in the Open era, only
behind the 2012 Australian Open final. By winning the 2012 US Open, Murray became the first British man since Fred Perry in 1936 to win a Grand Slam singles
title, and the first British man in the Open Era to do so. The match is a significant part of the rivalry between the two players. This match also marked a
milestone for Murray, as it was his 100th match win at a grand slam tournament.
</item 5>

<item 6>
Tennessee
Tennessee (i/tɛnᵻˈsiː/) (Cherokee: ᏔᎾᏏ, Tanasi) is a state located in the southeastern United States. Tennessee is the 36th largest and the 17th most populous
of the 50 United States. Tennessee is bordered by Kentucky and Virginia to the north, North Carolina to the east, Georgia, Alabama, and Mississippi to the
south, and Arkansas and Missouri to the west. The Appalachian Mountains dominate the eastern part of the state, and the Mississippi River forms the state's
western border. Tennessee's capital and second largest city is Nashville, which has a population of 601,222. Memphis is the state's largest city, with a
population of 653,450.
</item 6>

<item 7>
2018 US Open – Men's Singles
Men's Singles 2018 US Open Champion Novak Djokovic Runner - up Juan Martín del Potro Final score 6 -- 3, 7 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8 WC) Seeds 32
Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 US
Open 2019 →
</item 7>

<item 8>
Cape Knowles
Cape Knowles () is a cape rising to , marking the northern side of the entrance to Hilton Inlet, on the east coast of Palmer Land, Antarctica. It was discovered
by members of East Base of the U.S. Antarctic Service in 1940, and named for geologist Paul H. Knowles, leader of the East Base sledging party that surveyed
this coast as far south as Hilton Inlet.
</item 8>

<item 9>
Oklahoma City
Oklahoma City was settled on April 22, 1889, when the area known as the "Unassigned Lands" was opened for settlement in an event known as "The Land Run". Some
10,000 homesteaders settled the area that would become the capital of Oklahoma. The town grew quickly; the population doubled between 1890 and 1900. Early
leaders of the development of the city included Anton Classen, John Shartel, Henry Overholser and James W. Maney.
</item 9>

<item 10>
1993 US Open – Men's Doubles
The Men's Doubles tournament at the 1993 US Open was held from August 30 to September 12, 1993, on the outdoor hard courts at the USTA National Tennis Center in
New York City, United States. Ken Flach and Rick Leach won the title, defeating Karel Nováček and Martin Damm in the final.
</item 10>

<item 11>
Tennessee
Capital punishment has existed in Tennessee at various times since statehood. Before 1913 the method of execution was hanging. From 1913 to 1915 there was a
hiatus on executions but they were reinstated in 1916 when electrocution became the new method. From 1972 to 1978, after the Supreme Court ruled (Furman v.
Georgia) capital punishment unconstitutional, there were no further executions. Capital punishment was restarted in 1978, although those prisoners awaiting
execution between 1960 and 1978 had their sentences mostly commuted to life in prison. From 1916 to 1960 the state executed 125 inmates. For a variety of
reasons there were no further executions until 2000. Since 2000, Tennessee has executed six prisoners and has 73 prisoners on death row (as of April 2015).
</item 11>

<item 12>
2011 Valencia Open 500 – Doubles
Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions,
defeating Eric Butorac and Jean-Julien Rojer in the final.
</item 12>

<item 13>
2018 Wimbledon Championships
2018 Wimbledon Championships Date 2 -- 15 July Edition 132nd Grand Slam (ITF) Draw 128S / 64D / 48XD Prize money £34,000,000 Surface Grass Location Church Road
SW19, Wimbledon, London,
</item 13>

<item 14>
New York City
The annual United States Open Tennis Championships is one of the world's four Grand Slam tennis tournaments and is held at the National Tennis Center in
Flushing Meadows-Corona Park, Queens. The New York Marathon is one of the world's largest, and the 2004–2006 events hold the top three places in the marathons
with the largest number of finishers, including 37,866 finishers in 2006. The Millrose Games is an annual track and field meet whose featured event is the
Wanamaker Mile. Boxing is also a prominent part of the city's sporting scene, with events like the Amateur Boxing Golden Gloves being held at Madison Square
Garden each year. The city is also considered the host of the Belmont Stakes, the last, longest and oldest of horse racing's Triple Crown races, held just over
the city's border at Belmont Park on the first or second Sunday of June. The city also hosted the 1932 U.S. Open golf tournament and the 1930 and 1939 PGA
Championships, and has been host city for both events several times, most notably for nearby Winged Foot Golf Club.
</item 14>

<item 15>
2011 Wimbledon Championships
The 2011 Wimbledon Championships was a tennis tournament played on grass courts at the All England Lawn Tennis and Croquet Club in Wimbledon, London in England.
It was the 125th edition of the Wimbledon Championships and were held from 20 June to 3 July 2011. It was the third Grand Slam tennis event of the year and was
part of the ATP World Tour, the WTA Tour, the ITF Junior Tour and the NEC Tour. The championships were organised by the All England Lawn Tennis and Croquet Club
and the International Tennis Federation.
</item 15>

<item 16>
List of Grand Slam women's doubles champions
Althea Gibson, Renée Schuurman, Helen Gourlay Cawley, Anne Smith, Kathy Jordan, Cara Black, / Liezel Huber, Sara Errani, Roberta Vinci, Bethanie Mattek - Sands,
Lucie Šafářová
</item 16>

<item 17>
Hyderabad
Hyderabad's role in the pearl trade has given it the name "City of Pearls" and up until the 18th century, the city was also the only global trading centre for
large diamonds. Industrialisation began under the Nizams in the late 19th century, helped by railway expansion that connected the city with major ports. From
the 1950s to the 1970s, Indian enterprises, such as Bharat Heavy Electricals Limited (BHEL), Nuclear Fuel Complex (NFC), National Mineral Development
Corporation (NMDC), Bharat Electronics (BEL), Electronics Corporation of India Limited (ECIL), Defence Research and Development Organisation (DRDO), Hindustan
Aeronautics Limited (HAL), Centre for Cellular and Molecular Biology (CCMB), Centre for DNA Fingerprinting and Diagnostics (CDFD), State Bank of Hyderabad (SBH)
and Andhra Bank (AB) were established in the city. The city is home to Hyderabad Securities formerly known as Hyderabad Stock Exchange (HSE), and houses the
regional office of the Securities and Exchange Board of India (SEBI).
</item 17>

<item 18>
Table tennis at the 2012 Summer Olympics – Men's singles
The men's singles table tennis event was part of the table tennis programme at the 2012 Summer Olympics in London. The event took place from Saturday 28 July to
Thursday 2 August 2012 at ExCeL London. The tournament was a single elimination tournament with a third place playoff played between the two losing
semi-finalists. In the 2008 event all three medals were won by Chinese athletes with Ma Lin taking gold.
</item 18>

<item 19>
1999 Wimbledon Championships – Men's Singles
Pete Sampras successfully defended his title, defeating Andre Agassi in the final, 6–3, 6–4, 7–5 to win the Gentlemen's Singles tennis title at the 1999
Wimbledon Championships. With this win, his sixth at Wimbledon, Sampras broke Björn Borg's then open era record of five Wimbledon titles, and equalled Roy
Emerson's then record of twelve Grand Slam titles. Sampras' victory over Agassi in the final is often cited as one of the greatest performances in a Wimbledon
final. However, despite his victory, Sampras lost his No. 1 ranking when the ATP rankings were updated a day later to Agassi, who in addition to his run to the
Wimbledon Final, had recently won the 1999 French Open.
</item 19>

<item 20>
2015 Wimbledon Championships
The 2015 Wimbledon Championships was a Grand Slam tennis tournament which took place at the All England Lawn Tennis and Croquet Club in Wimbledon, London,
United Kingdom, from 29 June to 12 July 2015.
</item 20>

<item 21>
Hyderabad
Although the city is not particularly noted for theatre and drama, the state government promotes theatre with multiple programmes and festivals in such venues
as the Ravindra Bharati, Shilpakala Vedika and Lalithakala Thoranam. Although not a purely music oriented event, Numaish, a popular annual exhibition of local
and national consumer products, does feature some musical performances. The city is home to the Telugu film industry, popularly known as Tollywood and as of
2012[update], produces the second largest number of films in India behind Bollywood. Films in the local Hyderabadi dialect are also produced and have been
gaining popularity since 2005. The city has also hosted international film festivals such as the International Children's Film Festival and the Hyderabad
International Film Festival. In 2005, Guinness World Records declared Ramoji Film City to be the world's largest film studio.
</item 21>

<item 22>
2017 US Open – Women's Singles
Women's Singles 2017 US Open Champion Sloane Stephens Runner - up Madison Keys Final score 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events Singles
men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2016 US Open 2018 →
</item 22>

<item 23>
Beyoncé
Beyoncé Giselle Knowles was born in Houston, Texas, to Celestine Ann "Tina" Knowles (née Beyincé), a hairdresser and salon owner, and Mathew Knowles, a Xerox
sales manager. Beyoncé's name is a tribute to her mother's maiden name. Beyoncé's younger sister Solange is also a singer and a former member of Destiny's
Child. Mathew is African-American, while Tina is of Louisiana Creole descent (with African, Native American, French, Cajun, and distant Irish and Spanish
ancestry). Through her mother, Beyoncé is a descendant of Acadian leader Joseph Broussard. She was raised in a Methodist household.
</item 23>

<item 24>
2018 Wimbledon Championships
000,000 Surface Grass Location Church Road SW19, Wimbledon, London, United Kingdom Venue All England Lawn Tennis and Croquet Club Champions Men's Singles Novak
Djokovic Women's Singles Angelique Kerber Men's Doubles Mike Bryan / Jack Sock Women's Doubles Barbora Krejčíková / Kateřina Siniaková Mixed Doubles Alexander
Peya / Nicole Melichar Boys' Singles Tseng Chun - hsin Girls' Singles Iga Świątek Boys' Doubles Yankı Erel / Otto Virtanen Girls' Doubles Wang Xinyu / Wang Xiyu
Gentlemen's Invitation Doubles Tommy Haas / Mark Philippoussis Ladies' Invitation Doubles Kim Clijsters / Rennae Stubbs Senior Gentlemen's Invitation Doubles
Jonas Björkman / Todd Woodbridge Wheelchair Men's Singles Stefan Olsson Wheelchair Women's Singles Diede de Groot Wheelchair Men's Doubles Alfie Hewett / Gordon
Reid Wheelchair Women's Doubles Diede de Groot / Yui Kamiji Wheelchair Quad Doubles Andrew Lapthorne / David Wagner ← 2017 Wimbledon Championships 2019 →
</item 24>

<item 25>
2010 Sony Ericsson Open – Men's Singles
Andy Roddick beat Tomáš Berdych 7–5, 6–4 to win his first Masters 1000 event since 2006. It was his second title at the Sony Ericsson Open and his second title
of 2010.
</item 25>

<item 26>
2015 Australian Open – Men's Singles
Men's Singles 2015 Australian Open Champion Novak Djokovic Runner - up Andy Murray Final score 7 -- 6, 6 -- 7, 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC)
Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ←
2014 Australian Open 2016 →
</item 26>

<item 27>
1995 Open 13
The 1995 Open 13 was a men's Association of Tennis Professionals tennis tournament held in Marseille, France and played on indoor carpet courts. The event was
part of the World Series of the 1995 ATP Tour. It was the third edition of the tournament and was held from 6 February to 13 February 1995. Boris Becker won the
singles title.
</item 27>

<item 28>
Tallahassee, Florida
Tallahassee / ˌtæləˈhæsi / is the capital of the U.S. state of Florida. It is the county seat and only incorporated municipality in Leon County. Tallahassee
became the capital of Florida, then the Florida Territory, in 1824. In 2016, the population was 190,894, making it the 7th - largest city in the U.S state of
Florida, and the 126th - largest city in the United States. The population of the Tallahassee metropolitan area was 379,627 as of 2016. Tallahassee is the
largest city in the Florida Panhandle region, and the main center for trade and agriculture in the Florida Big Bend and Southwest Georgia regions.
</item 28>

<item 29>
2007 Guangzhou International Women's Open
The 2007 Guangzhou International Women's Open was a tennis tournament played on outdoor hard courts. It was the 4th edition of the Guangzhou International
Women's Open, and was a Tier III event on the 2007 Sony Ericsson WTA Tour. It was held in Guangzhou, People's Republic of China, from September 24 through
September 30, 2009. Total prize money for the tournament was $175,000.
</item 29>

<item 30>
Chattanooga, Tennessee
Chattanooga is a city in the U.S. state of Tennessee, with a population of 177,571 in 2016. The fourth - largest Tennessee city, it is the seat of Hamilton
County. Located in southeastern Tennessee, on the Tennessee River, served by multiple railroads and Interstate highways, Chattanooga is a transit hub.
Chattanooga lies 120 miles (190 km) northwest of Atlanta, Georgia, 120 miles (190 km) southwest of Knoxville, Tennessee, 135 miles (217 km) southeast of
Nashville, Tennessee, 120 miles (190 km) northeast of Huntsville, Alabama, and 148 miles (238 km) northeast of Birmingham, Alabama.
</item 30>

<item 31>
2011 Family Circle Cup – Doubles
Mirza and Vesnina reached the final, where they won against the American pair of Bethanie Mattek-Sands and Meghann Shaughnessy 6–4, 6–4.
</item 31>

<item 32>
Tennessee
The capital is Nashville, though Knoxville, Kingston, and Murfreesboro have all served as state capitals in the past. Memphis has the largest population of any
city in the state. Nashville's 13-county metropolitan area has been the state's largest since c. 1990. Chattanooga and Knoxville, both in the eastern part of
the state near the Great Smoky Mountains, each has approximately one-third of the population of Memphis or Nashville. The city of Clarksville is a fifth
significant population center, some 45 miles (72 km) northwest of Nashville. Murfreesboro is the sixth-largest city in Tennessee, consisting of some 108,755
residents.
</item 32>

<item 33>
US Open (tennis)
In 1978 the tournament moved from the West Side Tennis Club, Forest Hills, Queens to the larger USTA National Tennis Center in Flushing Meadows, Queens, three
miles to the north. In the process, the tournament switched the court surface from clay, used in the last three years at Forest Hills, to hard courts. Jimmy
Connors is the only individual to have won US Open singles titles on all three surfaces (grass, clay, hardcourt), while Chris Evert is the only woman to win on
two surfaces (clay, hardcourt). The US Open is the only Grand Slam tournament that has been played every year since its inception. During the 2006 US Open, the
complex was renamed the USTA Billie Jean King National Tennis Center in honor of four - time tournament champion and women's tennis pioneer Billie Jean King.
</item 33>

<item 34>
St. John's, Newfoundland and Labrador
St. John's served as the capital city of the Colony of Newfoundland and the Dominion of Newfoundland before Newfoundland became Canada's tenth province in 1949.
The city now serves as the capital of Newfoundland and Labrador, therefore the provincial legislature is located in the city. The Confederation Building,
located on Confederation Hill, is home to the House of Assembly along with the offices for the Members of the House of Assembly (MHAs) and Ministers. The city
is represented by ten MHAs, four who are members of the governing Progressive Conservative Party, three that belong to the New Democratic Party (NDP), and three
that belong to the Liberal Party. Lorraine Michael, leader of the NDP since 2006, represents the district of Signal Hill-Quidi Vidi.
</item 34>

<item 35>
Oklahoma City
Oklahoma City is the annual host of the Big 12 Baseball Tournament, the World Cup of Softball, and the annual NCAA Women's College World Series. The city has
held the 2005 NCAA Men's Basketball First and Second round and hosted the Big 12 Men's and Women's Basketball Tournaments in 2007 and 2009. The major
universities in the area – University of Oklahoma, Oklahoma City University, and Oklahoma State University – often schedule major basketball games and other
sporting events at Chesapeake Energy Arena and Chickasaw Bricktown Ballpark, although most home games are played at their campus stadiums.
</item 35>

<item 36>
1992 BMW Open
The 1992 BMW Open was an Association of Tennis Professionals men's tennis tournament held in Munich, Germany. It was the 76th edition of the edition of the
tournament and was held from 27 April through 4 May 1992. Magnus Larsson won the singles title.
</item 36>

<item 37>
Tennessee
Tennessee is known as the "Volunteer State", a nickname some claimed was earned during the War of 1812 because of the prominent role played by volunteer
soldiers from Tennessee, especially during the Battle of New Orleans. Other sources differ on the origin of the state nickname; according to the Columbia
Encyclopedia, the name refers to volunteers for the Mexican–American War. This explanation is more likely, because President Polk's call for 2,600 nationwide
volunteers at the beginning of the Mexican-American War resulted in 30,000 volunteers from Tennessee alone, largely in response to the death of Davy Crockett
and appeals by former Tennessee Governor and now Texas politician, Sam Houston.
</item 37>

<item 38>
US Open (tennis)
The US Open is held annually, starting on the last Monday in August, and lasting for two weeks into September, with the middle weekend coinciding with the Labor
Day holiday. The main tournament consists of five event championships: men's and women's singles, men's and women's doubles, and mixed doubles, with additional
tournaments for senior, junior, and wheelchair players. Since 1978, the tournament has been played on acrylic hard courts at the USTA Billie Jean King National
Tennis Center in Flushing Meadows -- Corona Park, Queens, New York City. The US Open is owned and organized by the United States Tennis Association (USTA), a
not - for - profit organization. Net proceeds from ticket sales, sponsorships, and television deals are used to promote the development of tennis in the United
States.
</item 38>

<item 39>
Oklahoma
Oklahoma had 598 incorporated places in 2010, including four cities over 100,000 in population and 43 over 10,000. Two of the fifty largest cities in the United
States are located in Oklahoma, Oklahoma City and Tulsa, and 65 percent of Oklahomans live within their metropolitan areas, or spheres of economic and social
influence defined by the United States Census Bureau as a metropolitan statistical area. Oklahoma City, the state's capital and largest city, had the largest
metropolitan area in the state in 2010, with 1,252,987 people, and the metropolitan area of Tulsa had 937,478 residents. Between 2000 and 2010, the cities that
led the state in population growth were Blanchard (172.4%), Elgin (78.2%), Jenks (77.0%), Piedmont (56.7%), Bixby (56.6%), and Owasso (56.3%).
</item 39>

<item 40>
Australian Open
The Australian Open is a tennis tournament held annually over the last fortnight of January in Melbourne, Australia. First held in 1905, the tournament is
chronologically the first of the four Grand Slam tennis events of the year -- the other three being the French Open, Wimbledon and the US Open. It features
men's and women's singles; men's, women's and mixed doubles and junior's championships; as well as wheelchair, legends and exhibition events. Prior to 1988 the
tournament had been played on grass courts, but since then two types of hardcourt surfaces have been used at Melbourne Park -- green coloured Rebound Ace up to
2007 and, afterwards, blue Plexicushion.
</item 40>

<item 41>
1971 Swedish Open
The 1971 Swedish Open was a combined men's and women's tennis tournament played on outdoor clay courts held in Båstad, Sweden. The event was classified as a
Group C category tournament and was part of the 1971 Grand Prix circuit. It was the 24th edition of the tournament and was held from 5 July through 11 July
1971. Ilie Năstase and Helga Masthoff won the singles titles.
</item 41>

<item 42>
1990 US Open (tennis)
The 1990 US Open was a tennis tournament played on outdoor hard courts at the USTA National Tennis Center in New York City in the United States. It was the
110th edition of the US Open and was held from August 27 to September 9, 1990.
</item 42>

<item 43>
Municipal Stadium (Kansas City, Missouri)
After the 1972 baseball season, the Royals moved to Royals Stadium in the Truman Sports Complex. The Royals won the final game (and event) at Municipal Stadium,
a 4 -- 0 win over the Texas Rangers on October 4, 1972, in also the final Major League game managed by Hall of Famer Ted Williams. Amos Otis scored the final
run in Municipal Stadium history and Ed Kirkpatrick had the final hit. Four days prior Gene Tenace of the Oakland A's hit the final home run, and John Mayberry
hit the final Royals home run the night before.
</item 43>

<item 44>
Andy Roddick
In 2015, Roddick played for the Austin Aces in World Team Tennis. This was his eighth season in World Team Tennis and the fifth team for which he has played. He
was also the 2015 Champion of the QQQ Champions Series; a feat that he repeated again in 2017.
</item 44>

<item 45>
2016 Wimbledon Championships
Novak Djokovic was the two - time defending champion in the Gentlemen's Singles, but he lost in the third round to Sam Querrey, ending a 30 - match winning
streak in Grand Slams and Djokovic's hopes of becoming the first man to achieve the golden calendar slam. The Gentlemen's Singles title was won by Andy Murray.
Serena Williams successfully defended her Ladies' Singles title and equaled Steffi Graf's Open Era record of 22 major singles titles.
</item 45>

<item 46>
2017 Australian Open – Men's Singles
Men's Singles 2017 Australian Open Champion Roger Federer Runner - up Rafael Nadal Final score 6 -- 4, 3 -- 6, 6 -- 1, 3 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2016 Australian Open 2018 →
</item 46>

<item 47>
Czechoslovakia
Several accomplished professional tennis players including Ivan Lendl, Jan Kodeš, Miloslav Mečíř, Hana Mandlíková, Martina Hingis, Martina Navratilova, Jana
Novotna, Petra Kvitová and Daniela Hantuchová were born in Czechoslovakia.
</item 47>

<item 48>
Gleason, Tennessee
Gleason is a town in Weakley County, Tennessee, United States. The population was 1,375 at the 2017 census. The city also holds the annual Tater Town Parade and
festival in the fall, and the Hometown Christmas event in the winter. The Ladies High School basketball team, the Lady Bulldogs, has won the State Championship
on three separate occasions, in 1992, 1999 and 2007.
</item 48>

<item 49>
2018 U.S. Open (golf)
The 2018 United States Open Championship was the 118th U.S. Open, held June 14 -- 17 at Shinnecock Hills Golf Club in Shinnecock Hills, New York, about eighty
miles (130 km) east of New York City on Long Island; it was the fifth time the U.S. Open was held at this course.
</item 49>

<item 50>
Oklahoma City
Oklahoma City is the capital and largest city of the state of Oklahoma. The county seat of Oklahoma County, the city ranks 27th among United States cities in
population. The population grew following the 2010 Census, with the population estimated to have increased to 620,602 as of July 2014. As of 2014, the Oklahoma
City metropolitan area had a population of 1,322,429, and the Oklahoma City-Shawnee Combined Statistical Area had a population of 1,459,758 (Chamber of
Commerce) residents, making it Oklahoma's largest metropolitan area. Oklahoma City's city limits extend into Canadian, Cleveland, and Pottawatomie counties,
though much of those areas outside of the core Oklahoma County area are suburban or rural (watershed). The city ranks as the eighth-largest city in the United
States by land area (including consolidated city-counties; it is the largest city in the United States by land area whose government is not consolidated with
that of a county or borough).
</item 50>
=== END ITEM id=c6999f6e0badc587 ===
