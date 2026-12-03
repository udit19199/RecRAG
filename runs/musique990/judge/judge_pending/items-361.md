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

=== ITEM id=8e826470c9ff3547 ===
Gold sentences and facts:
Sentence 0: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 0.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 0.1: Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810.
  Fact 0.2: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 0.3: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 0.4: A decade after the 1973 oil crisis, Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 0.5: A decade after the 1973 oil crisis, Honda, Toyota and Nissan opened US assembly plants.
  Fact 0.6: Honda, Toyota and Nissan established luxury divisions Acura, Lexus and Infiniti, respectively.
  Fact 0.7: Honda, Toyota and Nissan established their luxury divisions to distinguish themselves from their mass-market brands.
Sentence 1: The is a subcompact car produced by Japanese automaker Daihatsu since 2004, and also sold as the . The Passo is sold at "Toyota Corolla Store" Japanese dealerships.
  Fact 1.0: The unnamed subcompact car is produced by Japanese automaker Daihatsu since 2004.
  Fact 1.1: The unnamed subcompact car is also sold under another name that is missing from the sentence.
  Fact 1.2: The Passo is sold at "Toyota Corolla Store" Japanese dealerships.
Sentence 2: The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand, Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the North American version of the KA9 series Honda Legend.
  Fact 2.0: The Acura Legend is a mid-size luxury/executive car manufactured by Honda.
  Fact 2.1: The Acura Legend was sold in the U.S., Canada, and parts of China under Honda's luxury brand, Acura.
  Fact 2.2: The Acura Legend was sold from 1985 to 1995.
  Fact 2.3: The Acura Legend was sold as a sedan, which was classified as a full-size car.
  Fact 2.4: The Acura Legend was sold as a coupe, which was classified as a mid-size car.
  Fact 2.5: The Acura Legend's coupe classification is set up similarly to how the Honda Accord is set up today.
  Fact 2.6: The Acura Legend was the first flagship sedan sold under the Acura nameplate.
  Fact 2.7: The flagship sedan was renamed in 1996 as the Acura 3.5RL.
  Fact 2.8: The Acura 3.5RL was the North American version of the KA9 series Honda Legend.

Retrieved items:
<item 1>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 1>

<item 2>
Packard Automotive Plant
The Packard plant was opened in 1903 and at the time was considered the most modern automobile manufacturing facility in the world, with skilled craftsmen
involved in over eighty trades. The factory complex closed in 1958, though other businesses operated on the premises or used it for storage until the late
1990s.
</item 2>

<item 3>
White Motor Company
The White Motor Company was an American automobile, truck, bus and agricultural tractor manufacturer from 1900 until 1980. The company also produced bicycles,
roller skates, automatic lathes, and sewing machines. Before World War II, the company was based in Cleveland, Ohio. White Diesel Engine Division in
Springfield, Ohio, manufactured diesel engine generators, which powered U.S. military equipment and infrastructure, namely Army Nike and Air Force Bomarc launch
complexes, and other guided missile installations and proving grounds, sections of SAGE and DEW Line stations, radars, combat direction centers and other ground
facilities of the U.S. aerospace defense ring, such as the Texas Towers.
</item 3>

<item 4>
Daihatsu Charmant
The Daihatsu Charmant is a subcompact sedan built by Daihatsu of Japan, based on the Toyota Corolla. It was replaced by the Daihatsu Applause. The Charmant was
originally a spin-off of the Toyota Corolla of the 1970s; model changes paralleled those of the Corolla. All Charmants were fitted with Toyota inline-four
engines, ranging from 1.2 to 1.6 litres. The word "charmant" is French for charming.
</item 4>

<item 5>
Ford Corsair
The name Ford Corsair was used both for a car produced by Ford of Britain between 1963 and 1970 and for an unrelated Nissan based automobile marketed by Ford
Australia between 1989 and 1992.
</item 5>

<item 6>
Automotive industry
Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5
Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France
3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China
1,715,871
</item 6>

<item 7>
Datsun 1500, 1600, 2000 Roadster
The Datsun 1500/1600/2000 Roadster, also known as the Datsun Fairlady in certain markets, is a sports car produced by Datsun in Japan from 1961 to 1970. It made
its debut at the Tokyo Motor show in 1961, several months before the roll-out of the MGB.
</item 7>

<item 8>
Acura RDX
Second generation Acura RDX 2013 Acura RDX Overview Production Mar 2012 -- present Model years 2013 -- present Assembly East Liberty, Ohio, United States East
Liberty Auto Plant Powertrain Engine 3.0 L J30Y1 V6 (China Only) 3.5 L J35Y V6 Transmission 6 - speed automatic Dimensions Wheelbase 105.7 inches (9 foot 6
inches Length 183.7 inches (16 ft 7 inches Width 73 inches (6 foot 7 inches) Height 64.2 inches (5 foot 8 inches Curb weight 3,717 lb (1,686 kg) (FWD) 3,838 lb
(1,741 kg) (AWD)
</item 8>

<item 9>
Datsun
Datsun (, ) is an automobile brand owned by Nissan. Datsun's original production run began in 1931. From 1958 to 1986, only vehicles exported by Nissan were
identified as Datsun. By 1986 Nissan had phased out the Datsun name, but re-launched it in June 2013 as the brand for low-cost vehicles manufactured for
emerging markets.
</item 9>

<item 10>
Infiniti Kuraza
The Infiniti Kuraza is a concept car designed by Nissan, under the Infiniti brand at the Nissan Technical Center in Atsugi, Japan, headed by product design
director Kojii Nagano. It made its world debut in Detroit, at the 2005 North American International Auto Show. The Infiniti Kuraza ultimately never made it to
production.
</item 10>

<item 11>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
</item 11>

<item 12>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 12>

<item 13>
American Thermos Bottle Company Laurel Hill Plant
The American Thermos Bottle Company Laurel Hill Plant, located in the Laurel Hill section of Norwich, Connecticut, in the United States, includes 11
contributing buildings and two other contributing structures. The original plant was built during 1912–13 and used a historic Italianate house as a company
office building. The plant was the primary factory where Thermos brand vacuum flask bottles were manufactured from 1913 to 1984. The plant is historically
significant to its connection to the Thermos Company and the history of Norwich. The complex is architecturally significant because it displays the adaptive use
of industrial mill design to new industry. It was added to the National Register of Historic Places in 1989.
</item 13>

<item 14>
Henry Ford
Although Ford did not invent the automobile or the assembly line, he developed and manufactured the first automobile that many middle-class Americans could
afford. In doing so, Ford converted the automobile from an expensive curiosity into a practical conveyance that would profoundly impact the landscape of the
20th century. His introduction of the Model T automobile revolutionized transportation and American industry. As the owner of the Ford Motor Company, he became
one of the richest and best-known people in the world. He is credited with "Fordism": mass production of inexpensive goods coupled with high wages for workers.
Ford had a global vision, with consumerism as the key to peace. His intense commitment to systematically lowering costs resulted in many technical and business
innovations, including a franchise system that put dealerships throughout most of North America and in major cities on six continents. Ford left most of his
vast wealth to the Ford Foundation and arranged for his family to control the company permanently.
</item 14>

<item 15>
Automeccanica
In 1988 it acquired its former "father" company, "Autokinitoviomihania Ellados" and the latter's factory in Thiva. Automeccanica went out of the
car-construction business in 1995.
</item 15>

<item 16>
Datsun DC-3
The Datsun DC-3 was a lightweight automobile produced by Nissan and sold under the Datsun brand in 1952. The series was a predecessor to the Fairlady sports
cars, and succeeded the pre-war Road Star. It was powered by the 860 cc Nissan D10 straight-four engine which produced and could propel the DC-3 to . The side
badges read "Datsun 20" ("20" meaning 20PS). Leaf springs were used in the suspension, and a three-speed manual transmission was specified. Four people could
ride in the DC-3. Only 50 DC-3s were ever built; of these, 30 were sold (the remaining cars were converted back into trucks). A variant of the DC-3 was the
Datsun 5147 pickup.
</item 16>

<item 17>
Janesville Assembly Plant
Janesville Assembly Plant is a former automobile factory owned by General Motors located in Janesville, Wisconsin. Opened in 1919, it was the oldest operating
GM plant when it was largely idled in December 2008, and ceased all remaining production on April 23, 2009. The demolition of the plant began in April 2018.
</item 17>

<item 18>
Dell
Dell assembled computers for the EMEA market at the Limerick facility in the Republic of Ireland, and once employed about 4,500 people in that country. Dell
began manufacturing in Limerick in 1991 and went on to become Ireland's largest exporter of goods and its second-largest company and foreign investor. On
January 8, 2009, Dell announced that it would move all Dell manufacturing in Limerick to Dell's new plant in the Polish city of Łódź by January 2010. European
Union officials said they would investigate a €52.7million aid package the Polish government used to attract Dell away from Ireland. European Manufacturing
Facility 1 (EMF1, opened in 1990) and EMF3 form part of the Raheen Industrial Estate near Limerick. EMF2 (previously a Wang facility, later occupied by
Flextronics, situated in Castletroy) closed in 2002,[citation needed] and Dell Inc. has consolidated production into EMF3 (EMF1 now[when?] contains only
offices). Subsidies from the Polish government did keep Dell for a long time.
</item 18>

<item 19>
Acura MDX
The Acura MDX, or Honda MDX as known in Japan and Australia (only the first generation was imported), is a mid-size three-row luxury crossover, produced by the
Japanese automaker Honda under its Acura luxury nameplate since 2000. The alphanumeric moniker stands for "Multi-Dimensional luxury". According to Honda, the
MDX is the best-selling three-row luxury crossover of all time, with cumulative U.S. sales expected to surpass 700,000 units before the end of 2014. It has
ranked as the second-best selling luxury crossover after the Lexus RX, which offers only two rows of seats.
</item 19>

<item 20>
Acura EL
The Acura EL is a subcompact executive car that was built at Honda's Alliston, Ontario, plant, and also the first Acura built in Canada. The EL is a
badge-engineered Honda Civic with a higher level of features.
</item 20>

<item 21>
Hino Dutro
The Hino Dutro () is a light commercial truck shared with the Toyota Dyna, manufactured by Hino Motors. Like the Dyna and its twin Toyoace, the Dutro is built
on the U300 platform for standard cab, or U400 platform for the wide cab and offered in many different chassis type suitable for different purposes. The Dutro
took over from the earlier Ranger 2 (and Ranger 3), a badge-engineered version of Daihatsu's Delta series. Outside of Japan, it is also known as the '300
series'.
</item 21>

<item 22>
Toyota
From September 1947, Toyota's small - sized vehicles were sold under the name ``Toyopet ''(トヨペット). The first vehicle sold under this name was the Toyopet SA,
but it also included vehicles such as the Toyopet SB light truck, Toyopet Stout light truck, Toyopet Crown, Toyopet Master, and the Toyopet Corona. The word``
Toyopet (Japanese article)'' was a nickname given to the Toyota SA due to its small size, as the result of a naming contest the Toyota Company organized in
1947. However, when Toyota eventually entered the American market in 1957 with the Crown, the name was not well received due to connotations of toys and pets.
The name was soon dropped for the American market, but continued in other markets until the mid-1960s.
</item 22>

<item 23>
Pierce Manufacturing
Pierce Manufacturing is an American, Appleton, Wisconsin-based manufacturer of custom fire and rescue apparatus and a wholly owned subsidiary of Oshkosh
Corporation. Pierce was acquired by Oshkosh in 1996 and is currently the largest fire apparatus company in the world. The company was founded in 1913 by
Humphrey Pierce and his son Dudley as the Pierce Auto Body Works Inc., and concentrated on building custom truck bodies for the Ford Model T. The first
production facility was designed in 1917 and enlarged in 1918 by architect Wallace W. DeLong. From the 1960s to the early 1980s, Pierce was primarily known for
building custom bodies on commercial and other manufacturer's custom chassis, and was considered an original equipment manufacturer (OEM).
</item 23>

<item 24>
BMW
BMW cars have been officially sold in the United States since 1956 and manufactured in the United States since 1994. The first BMW dealership in the United
States opened in 1975. In 2016, BMW was the twelfth highest selling brand in the United States.
</item 24>

<item 25>
Brunswick Boat Group
The Brunswick Boat Group, headquartered in Knoxville, Tennessee, United States, is the largest maker of pleasure boats in the world. The company's net sales
were US$1.7 billion in 2008, and US$1.0 billion in 2012. The Boat Group makes Sea Ray, Bayliner and Meridian pleasure boats; Boston Whaler offshore fishing
boats; and Crestliner, Cypress Cay, Harris (formerly FloteBote), Lowe, Lund, Princecraft fishing, deck and pontoon boats. Brunswick is one of the largest boat
makers by units in Europe, with Quicksilver, Uttern and Valiant boat brands. In New Zealand, Brunswick also owns the Rayglass boat brand. Brunswick markets its
specialty boats through Brunswick Commercial and Government Products. Attwood and Kellogg boat parts and accessories, once a part of the group, are now a part
of the Mercury Marine group.
</item 25>

<item 26>
Ford Motor Company Assembly Plant
The Ford Richmond Plant, formally the Ford Motor Company Assembly Plant, in Richmond, California, was the largest assembly plant to be built on the West Coast
and its conversion to wartime production during World War II aided the United States' war effort. The plant is part of the Rosie the Riveter/World War II Home
Front National Historical Park and is listed on the National Register of Historic Places. It currently houses the National Park Service visitor center, several
private businesses and the Craneway Pavilion, an event venue.
</item 26>

<item 27>
Aerojet
Aerojet was an American rocket and missile propulsion manufacturer based primarily in Rancho Cordova, California, with divisions in Redmond, Washington, Orange
and Gainesville in Virginia, and Camden, Arkansas. Aerojet was owned by GenCorp. In 2013, Aerojet was merged by GenCorp with the former Pratt & Whitney
Rocketdyne to form Aerojet Rocketdyne.
</item 27>

<item 28>
Infiniti Q45
The Infiniti Q45 is a full-size luxury car which was sold by Nissan's Infiniti brand from 1989 until 2006. It is a rear wheel drive, four-door sedan powered by
a V8 engine. Early generations were based on the automaker's Japanese-market flagship sedan, the Nissan President, while models produced after 1996 were based
on the slightly smaller Nissan Cima. Exports of the Q45 ceased after 2006, but the Cima continued to be sold in Japan until August 2010, when production of both
the Cima and President ended.
</item 28>

<item 29>
Nissan Actic
The Nissan Actic was a concept car design study by Nissan Design America in La Jolla, California, and presented at the 2004 North American International Auto
Show. The vehicle itself is a crossover SUV style, with smooth, bullet-shaped bodywork that looks vaguely like a small Nissan Murano.
</item 29>

<item 30>
Levi Strauss & Co.
In 2002, the company closed its Valencia Street plant in San Francisco, which had opened the same year of the city's April 1906 earthquake. By the end of 2003,
the closure of Levi's last U.S. factory in San Antonio ended 150 years of jeans made in the USA. Production of a few higher - end, more expensive styles of
jeans resumed in the US several years later.
</item 30>

<item 31>
Acura Legend
The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand,
Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the
Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the
North American version of the KA9 series Honda Legend.
</item 31>

<item 32>
Norfolk Assembly
Norfolk Assembly was a Ford manufacturing plant that opened on April 20, 1925 on the Elizabeth River, near downtown Norfolk, Virginia -- closing in 2007.
</item 32>

<item 33>
LMV
LMV (Lidköping Mekaniska Verkstad) was a mechanical workshop in Lidköping, Sweden. They had plans for automobile production and in 1923 a prototype had been
made. The design was by Åke W Eklund. The car was impressive with its low weight (475 kg) and details well suited for the bad Swedish roads of the time. The car
was powered by a French four-cylinder CIMA engine with a Cozette carburettor. The car proved to be reliable, strong and with high acceleration. The plan was to
have various sub-contractors making the parts for the car and then having the parts assembled at the LMV plant. Via SKF Assar Gabrielsson, later founder of
Volvo, had many contacts with LMV, and it is possible that it was from LMV he got the idea to use several subcontractors.
</item 33>

<item 34>
Samcor
Ford South Africa was based in Port Elizabeth (now part of the Eastern Cape province) and had been operating since 1923. In the early 1980s, it had both a
vehicle assembly plant and an engine plant in Struandale, together with an older assembly plant in Neave. After the merger with Sigma and the formation of
Samcor, the engine plant continued to be operated by Samcor and in 2015 is still operating under Ford ownership. Both the assembly plants were closed and all
vehicle production transferred to Samcor's Silverton Assembly Plant in Pretoria. The Struandale assembly plant was subsequently sold to Delta Motor Corporation
(General Motors).
</item 34>

<item 35>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 35>

<item 36>
Delage
Delage was a French luxury automobile and racecar company founded in 1905 by Louis Delage in Levallois-Perret near Paris; it was acquired by Delahaye in 1935
and ceased operation in 1953.
</item 36>

<item 37>
Acura ZDX
The Acura ZDX is a mid-size luxury crossover SUV developed by Honda for its upmarket brand Acura. The car was originally scheduled to be called the Acura MSX.
The ZDX debuted at the 2009 New York International Auto Show on April 8, 2009. The vehicle was also the first to be completely designed at Acura's southern
California design studio in Torrance.
</item 37>

<item 38>
Automeccanica
Automeccanica was a Greek automobile producing company. Founded in 1979, it was one of the companies that produced the "passenger-utility" type of vehicle
popular in Greece at the time for tax categorization reasons. Its creators were former executives of "Autokinitoviomihania Ellados" (meaning 'Greek Car
Industry') a company founded in 1975 to also produce vehicles of this type – it assembled Italian Fissore models based on Fiat products, as well as other Fiat
models and variants. Automeccanica followed a different path, building the "Zebra" model, a passenger-utility car based on the "Daihatsu Charade", as well as
assembling the "Charade" itself. In 1985, when the law favoring the "Zebra"-type vehicles changed, Automeccanica stopped its production (after about 2,000 units
had been built) and started licence production of the Soviet Lada Niva model, while it developed its own cabrio-version of the car.
</item 38>

<item 39>
Intrall
Intrall, or International Truck Alliance, is a Russo-British automotive company with headquarters in London, England, and manufacturing in Poland. At the end of
2003, the company acquired from Intrall Treasury factory of Daewoo Motor Poland in Lublin, then operating from January 2004 to 2007 years, called Intrall
Poland. Under the new production in 2005, FSC Lublin and Honker models were produced under the "Intrall" brand. In 2006 the company acquired the rights to
produce models of trucks of the Czech brand Praga. A brand-new commercial van/truck was developed called the "Intrall Lubo".
</item 39>

<item 40>
Datsun Sports
The Datsun Sports (called Datsun Fairlady in the Japanese and Australian markets), was a series of roadsters produced by Nissan in the 1960s. The series was a
predecessor to the Z-car in the Fairlady line, and offered a competitor to the European MG, Triumph, Fiat and Alfa Romeo sports cars. The line began with the
1959 S211 and continued through 1970 with the SP311 and SR311 lines.
</item 40>

<item 41>
Infiniti J30
The Infiniti J30, or Nissan Leopard J Ferie in Japan, was a rear wheel drive luxury car. The J30 went into production on April 7, 1992 as a 1993 model to
replace the M30 (which was a coupe), and was launched in the United States after its competitor, the Lexus GS. The car was designed to slot between the smaller
G20 and the larger Q45, as Infiniti's first mid-size sedan to compete directly with the Acura Legend. Also, it was fairly small but featured rounded styling
uncharacteristic of the crowded executive car class, that is now reminiscent of a four-door coupé. Chief designer for the J30 was Jerry Hirshberg, president of
Nissan Design International (NDI) and exterior designer Doug Wilson in 1988-1989. Design work was frozen in 1989. In a promotional video produced in 1994, it
was referred to as a "personal luxury sedan" as attempt to define it as a four-door coupé. It has the round looks of the Nissan Altima/Bluebird U13.
</item 41>

<item 42>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 42>

<item 43>
Nissan Armada
On February 10, 2016, Nissan unveiled the second generation Armada at the Chicago Auto Show, and went on sale in August 2016 as a 2017 model. This version is
based on the Nissan Patrol and Infiniti QX80, and is assembled in Japan, except for the Endurance V8 engine, which is assembled in Decherd, Tennessee. The
Armada grew in length and width, but the wheelbase and height were moderately reduced. In addition to the Endurance V8, a seven - speed transmission was
introduced to improve fuel economy, acceleration and torque, along with an increase in horsepower from 317 to 390 hp at 5,200 rpm. The exterior moderately
differs from the updated Patrol, that was introduced in early 2014. As with the previous generation, the Armada continued to offer 2WD and 4WD and available in
SV, SL, and Platinum trims.
</item 43>

<item 44>
Datsun Type 12
The 1933 Datsun Type 12 was a small car produced by the Nissan corporation. The name Datsun was used by DAT for their line of small cars. After the DAT
corporation was absorbed into Nissan, these cars continued to be produced, and the original model name was maintained. The Type 12 was basically similar to the
earlier 1932 Type 11, but had a larger engine.
</item 44>

<item 45>
Cannondale Bicycle Corporation
The Cannondale Bicycle Corporation is an American division of Canadian conglomerate Dorel Industries that supplies bicycles. It is headquartered in Wilton,
Connecticut with manufacturing and assembly facilities in China.
</item 45>

<item 46>
1973 oil crisis
The crisis reduced the demand for large cars. Japanese imports, primarily the Toyota Corona, the Toyota Corolla, the Datsun B210, the Datsun 510, the Honda
Civic, the Mitsubishi Galant (a captive import from Chrysler sold as the Dodge Colt), the Subaru DL, and later the Honda Accord all had four cylinder engines
that were more fuel efficient than the typical American V8 and six cylinder engines. Japanese imports became mass-market leaders with unibody construction and
front-wheel drive, which became de facto standards.
</item 46>

<item 47>
Toyota Automobile Museum
The is a large museum showcasing Toyota's storied past. It is a large complex located in Nagakute city, a city close to Nagoya, Japan.
</item 47>

<item 48>
Daihatsu Boon
The is a subcompact car produced by Japanese automaker Daihatsu since 2004, and also sold as the . The Passo is sold at "Toyota Corolla Store" Japanese
dealerships.
</item 48>

<item 49>
Auburn Cord Duesenberg Automobile Museum
The Auburn Cord Duesenberg Automobile Museum is an automobile museum located in Auburn, Indiana in the United States. It is dedicated to preserving cars built
by Auburn Automobile, Cord Automobile, and Duesenberg Motors Company.
</item 49>

<item 50>
Ford Motor Company Edgewater Assembly Plant
The Ford Motor Company Edgewater Assembly Plant was located in Edgewater, Bergen County, New Jersey, United States. The factory began operations in 1930 and was
closed in 1955, having been replaced by the Mahwah Assembly plant. The building was built in 1929 and added to the National Register of Historic Places on
September 15, 1983, located at 309 River Road. The building was torn down in 2006 and replaced with a residential development.
</item 50>
=== END ITEM id=8e826470c9ff3547 ===

=== ITEM id=39b50c8e53667f69 ===
Gold sentences and facts:
Sentence 0: Abul Kalam Azad expressed concern over the likelihood of violent riots, to which Mountbatten replied:At least on this question I shall give you complete assurance. I shall see to it that there is no bloodshed and riot. I am a soldier and not a civilian. Once the partition is accepted in principle, I shall issue orders to see that there are no communal disturbances anywhere in the country. If there should be the slightest agitation, I shall adopt the sternest measures to nip the trouble in the bud. Jagmohan has stated that this and what followed shows the "glaring" "failure of the government machinery".On 3 June 1947, the partition plan was accepted by the Congress Working Committee. Boloji states that in Punjab there were no riots but there was communal tension, while Gandhi was reportedly isolated by Nehru and Patel and observed maun vrat (day of silence). Mountbatten visited Gandhi and said he hoped that he would not oppose the partition, to which Gandhi wrote the reply: "Have I ever opposed you?"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
  Fact 0.0: Abul Kalam Azad expressed concern over the likelihood of violent riots.
  Fact 0.1: Mountbatten replied to Azad's concern, saying that on this question he would give complete assurance.
  Fact 0.2: Mountbatten said he would see to it that there is no bloodshed and riot.
  Fact 0.3: Mountbatten said he is a soldier and not a civilian.
  Fact 0.4: Mountbatten said that once partition is accepted in principle, he would issue orders to see that there are no communal disturbances anywhere in the country.
  Fact 0.5: Mountbatten said that if there should be the slightest agitation, he would adopt the sternest measures to nip the trouble in the bud.
  Fact 0.6: Jagmohan has stated that this and what followed shows the 'glaring' 'failure of the government machinery'.
Sentence 1: The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise referred to the country of India.
  Fact 1.0: The partition plan was accepted by the Congress Working Committee on 3 June 1947.
  Fact 1.1: Boloji states that in Punjab there were no riots but there was communal tension.
  Fact 1.2: Gandhi was reportedly isolated by Nehru and Patel.
  Fact 1.3: Gandhi observed maun vrat (a day of silence).
  Fact 1.4: Mountbatten visited Gandhi and said he hoped that Gandhi would not oppose the partition.
  Fact 1.5: Gandhi wrote the reply: 'Have I ever opposed you?'
Sentence 2: Banna is a town, and one of twenty union councils in Battagram District in the Khyber Pakhtunkhwa province of Pakistan.
  Fact 2.0: The border between India and Pakistan within British India (the Radcliffe Line) was determined by a British Government-commissioned report.
  Fact 2.1: The Radcliffe Line report was prepared under the chairmanship of a London barrister, Sir Cyril Radcliffe.
  Fact 2.2: Pakistan came into being with two non-contiguous enclaves: East Pakistan (today Bangladesh) and West Pakistan.
  Fact 2.3: East Pakistan and West Pakistan are separated geographically by India.
  Fact 2.4: India was formed out of the majority Hindu regions of British India.
  Fact 2.5: Pakistan was formed from the majority Muslim areas of British India.

Retrieved items:
<item 1>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 1>

<item 2>
Bann Na Mohra
Bann Na Mohra is a town in the Islamabad Capital Territory of Pakistan. It is located at 33° 27' 50N 73° 22' 10E with an altitude of 562 metres (1847 feet).
</item 2>

<item 3>
Quran
The Quran describes itself as "the discernment" (al-furqān), "the mother book" (umm al-kitāb), "the guide" (huda), "the wisdom" (hikmah), "the remembrance"
(dhikr) and "the revelation" (tanzīl; something sent down, signifying the descent of an object from a higher place to lower place). Another term is al-kitāb
(The Book), though it is also used in the Arabic language for other scriptures, such as the Torah and the Gospels. The adjective of "Quran" has multiple
transliterations including "quranic", "koranic", and "qur'anic", or capitalised as "Qur'anic", "Koranic", and "Quranic". The term mus'haf ('written work') is
often used to refer to particular Quranic manuscripts but is also used in the Quran to identify earlier revealed books. Other transliterations of "Quran"
include "al-Coran", "Coran", "Kuran", and "al-Qurʼan".
</item 3>

<item 4>
Indian National Congress
The Indian National Congress (pronunciation (help info)) (INC, often called Congress) is a broadly based political party in India. Founded in 1885, it was the
first modern nationalist movement to emerge in the British Empire in Asia and Africa. From the late 19th century, and especially after 1920, under the
leadership of Mahatma Gandhi, Congress became the principal leader of the Indian independence movement, with over 15 million members and over 70 million
participants. Congress led India to independence from Great Britain, and powerfully influenced other anti-colonial nationalist movements in the British Empire.
</item 4>

<item 5>
History of India
Like other settled, agrarian societies in history, those in the Indian subcontinent have been attacked by nomadic tribes throughout its long history. In
evaluating the impact of Islam on the sub-continent, one must note that the northwestern sub-continent was a frequent target of tribes raiding from Central
Asia. In that sense, the Muslim intrusions and later Muslim invasions were not dissimilar to those of the earlier invasions during the 1st millennium. What does
however, make the Muslim intrusions and later Muslim invasions different is that unlike the preceding invaders who assimilated into the prevalent social system,
the successful Muslim conquerors retained their Islamic identity and created new legal and administrative systems that challenged and usually in many cases
superseded the existing systems of social conduct and ethics, even influencing the non-Muslim rivals and common masses to a large extent, though non-Muslim
population was left to their own laws and customs. They also introduced new cultural codes that in some ways were very different from the existing cultural
codes. This led to the rise of a new Indian culture which was mixed in nature, though different from both the ancient Indian culture and later westernized
modern Indian culture.
</item 5>

<item 6>
Myanmar
In English, the country is popularly known as either "Burma" or "Myanmar" i/ˈmjɑːnˌmɑːr/. Both these names are derived from the name of the majority Burmese
Bamar ethnic group. Myanmar is considered to be the literary form of the name of the group, while Burma is derived from "Bamar", the colloquial form of the
group's name. Depending on the register used, the pronunciation would be Bama (pronounced: [bəmà]) or Myamah (pronounced: [mjəmà]). The name Burma has been in
use in English since the 18th century.
</item 6>

<item 7>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of three provinces, Assam, Bengal and the Punjab, based on district - wide Hindu or Muslim majorities. The boundary demarcating
India and Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil
Service, the railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in
the dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into
existence at midnight on 14 -- 15 August 1947.
</item 7>

<item 8>
Islam in India
Islam arrived in North India in the 12th century via the Turkic invasions and has since become a part of India's religious and cultural heritage. Over the
centuries, there has been significant integration of Hindu and Muslim cultures across India and Muslims have played a notable role in economics, politics, and
culture of India.
</item 8>

<item 9>
Languages of India
The Eighth Schedule of the Indian Constitution lists 22 languages, which have been referred to as scheduled languages and given recognition, status and official
encouragement. In addition, the Government of India has awarded the distinction of classical language to Kannada, Malayalam, Odia, Sanskrit, Tamil and Telugu.
Classical language status is given to languages which have a rich heritage and independent nature.
</item 9>

<item 10>
Southeast Asia
Islam is the most widely practised religion in Southeast Asia, numbering approximately 240 million adherents which translate to about 40% of the entire
population, with majorities in Indonesia, Brunei, Malaysia and in Southern Philippines with Indonesia as the largest and most populated Muslim country around
the world. Countries in Southeast Asia practice many different religions. Buddhism is predominant in Thailand, Cambodia, Laos, Burma, Vietnam and Singapore.
Ancestor worship and Confucianism are also widely practised in Vietnam and Singapore. Christianity is predominant in the Philippines, eastern Indonesia, East
Malaysia and East Timor. The Philippines has the largest Roman Catholic population in Asia. East Timor is also predominantly Roman Catholic due to a history of
Portuguese rule.
</item 10>

<item 11>
Muslim world
The term Muslim world, also known as Islamic world and the Ummah (Arabic: أمة‎, meaning "nation" or "community") has different meanings. In a religious sense,
the Islamic Ummah refers to those who adhere to the teachings of Islam, referred to as Muslims. In a cultural sense, the Muslim Ummah refers to Islamic
civilization, exclusive of non-Muslims living in that civilization. In a modern geopolitical sense, the term "Islamic Nation" usually refers collectively to
Muslim-majority countries, states, districts, or towns.
</item 11>

<item 12>
Islam in India
Islam (Arabic: الإسلام) is the second-largest religion in India, with 14.2% of the country's population or approx. 200 million people identifying as adherents
of Islam (2018 estimate). It makes India the country with the largest Muslim population outside Muslim-majority countries. The majority of Indian Muslims belong
to the Sunni sect of Islam. The religion first arrived at the western coast of India when Arab traders as early as the 7th century CE came to coastal Malabar
and Konkan-Gujarat. Cheraman Juma Mosque in Kerala is thought to be the first mosque in India, built in 629 CE by Malik Deenar. Following an expedition by the
governor of Bahrain to Bharuch in the 7th century CE, immigrant Arab and Persian trading communities from South Arabia and the Persian Gulf began settling in
coastal Gujarat. Ismaili Shia Islam was introduced to Gujarat in the second half of the 11th century, when Fatimid Imam Al-Mustansir Billah sent missionaries to
Gujarat in 467 AH/1073 CE.
</item 12>

<item 13>
2011 Census of India
The religious data on India Census 2011 was released by the Government of India on 25 August 2015. Hindus are 79.8% (966.3 million), while Muslims are 14.23%
(172.2 million) in India. and Christians are 2.30% (28.7 million). According to the 2011 Census of India, there are 57,264 Parsis in India. For the first time,
a ``No religion ''category was added in the 2011 census. 2.87 million were classified as people belonging to`` No Religion'' in India in the 2011 census 0.24%
of India's population of 1.21 billion. Given below is the decade - by - decade religious composition of India until the 2011 census. There are six religions in
India that have been awarded ``National Minority ''status - Muslims, Christians, Sikhs, Jains, Buddhists and Parsis. Sunnis, Shias, Bohras, Agakhanis and
Ahmadiyyas were identified as sects of Islam in India.
</item 13>

<item 14>
History of India
At the same time it must be noted that overwhelming majority of Muslims in India are Indian natives converted to Islam. This factor also played an important
role in the synthesis of cultures.
</item 14>

<item 15>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 15>

<item 16>
Partition of India
"Within British India, the border between India and Pakistan (the Radcliffe Line) was determined by a British Government-commissioned report prepared under the
chairmanship of a London barrister, Sir Cyril Radcliffe. Pakistan came into being with two non-contiguous enclaves, East Pakistan (today Bangladesh) and West
Pakistan, separated geographically by India. India was formed out of the majority Hindu regions of British India, and Pakistan from the majority Muslim areas.
</item 16>

<item 17>
Abrahamic religions
The Abrahamic religions, also referred to collectively as Abrahamism, are a group of Semitic - originated religious communities of faith that claim descent from
the practices of the ancient Israelites and the worship of the God of Abraham. The term derives from a figure from the Bible known as Abraham. Abrahamic
religion was able to spread globally through Christianity being adopted by the Roman Empire in the 4th century and the Islamic Empire from the 7th century
onward. As a consequence, today the Abrahamic religions are one of the major divisions in comparative religion (along with Indian, Iranian, and East Asian
religions). Judaism, Christianity, and Islam are the largest Abrahamic religions in terms of numbers of adherents.
</item 17>

<item 18>
Umayyad Caliphate
From the caliphate's north-western African bases, a series of raids on coastal areas of the Visigothic Kingdom paved the way to the permanent occupation of most
of Iberia by the Umayyads (starting in 711), and on into south-eastern Gaul (last stronghold at Narbonne in 759). Hisham's reign witnessed the end of expansion
in the west, following the defeat of the Arab army by the Franks at the Battle of Tours in 732. In 739 a major Berber Revolt broke out in North Africa, which
was subdued only with difficulty, but it was followed by the collapse of Umayyad authority in al-Andalus. In India the Arab armies were defeated by the south
Indian Chalukya dynasty and by the north Indian Pratiharas Dynasty in the 8th century and the Arabs were driven out of India. In the Caucasus, the confrontation
with the Khazars peaked under Hisham: the Arabs established Derbent as a major military base and launched several invasions of the northern Caucasus, but failed
to subdue the nomadic Khazars.
</item 18>

<item 19>
Partition of Bengal (1905)
Due to these political protests, the two parts of Bengal were reunited on 12 December 1911. A new partition which divided the province on linguistic, rather
than religious grounds followed, with the Hindi, Oriya and Assamese areas separated to form separate administrative units: Bihar and Orissa Province was created
to the west, and Assam Province to the east. The administrative capital of British India was moved from Calcutta to New Delhi as well.
</item 19>

<item 20>
Nigeria
Nigeria is a religiously diverse society, with Islam and Christianity being the most widely professed religions. Nigerians are nearly equally divided into
Christians and Muslims, with a tiny minority of adherents of Animism and other religions. According to one recent estimate, over 40% of Nigeria's population
adheres to Islam (mainly Sunni, other branches are also present). Christianity is practised by 58% of the population (among them 74% are Protestant, 25% Roman
Catholic, 1% other Christian). Adherents of Animism and other religions collectively represent 1.4% of the population.
</item 20>

<item 21>
Hindus
The word Hindu is derived from the Indo - Aryan and Sanskrit word Sindhu, which means ``a large body of water '', covering`` river, ocean''. It was used as the
name of the Indus river and also referred to its tributaries. The actual term 'hindu' first occurs, states Gavin Flood, as ``a Persian geographical term for the
people who lived beyond the river Indus (Sanskrit: Sindhu) '', more specifically in the 6th - century BCE inscription of Darius I. The Punjab region, called
Sapta Sindhava in the Vedas, is called Hapta Hindu in Zend Avesta. The 6th - century BCE inscription of Darius I mentions the province of Hi (n) dush, referring
to northwestern India. The people of India were referred to as Hinduvān (Hindus) and hindavī was used as the adjective for Indian in the 8th century text
Chachnama. The term 'Hindu' in these ancient records is an ethno - geographical term and did not refer to a religion. The Arabic equivalent Al - Hind likewise
referred to the country of India.
</item 21>

<item 22>
Africa
Africans profess a wide variety of religious beliefs, and statistics on religious affiliation are difficult to come by since they are often a sensitive topic
for governments with mixed religious populations. According to the World Book Encyclopedia, Islam is the largest religion in Africa, followed by Christianity.
According to Encyclopædia Britannica, 45% of the population are Christians, 40% are Muslims, and 10% follow traditional religions. A small number of Africans
are Hindu, Buddhist, Confucianist, Baha'i, or Jewish. There is also a minority of people in Africa who are irreligious.
</item 22>

<item 23>
History of India
During this period, Bengal witnessed an intellectual awakening that is in some way similar to the Renaissance in Europe during the 16th century, although
Europeans of that age were not confronted with the challenge and influence of alien colonialism. This movement questioned existing orthodoxies, particularly
with respect to women, marriage, the dowry system, the caste system, and religion. One of the earliest social movements that emerged during this time was the
Young Bengal movement, which espoused rationalism and atheism as the common denominators of civil conduct among upper caste educated Hindus. It played an
important role in reawakening Indian minds and intellect across the sub-continent.
</item 23>

<item 24>
Partition of India
The Partition of India was the division of British India in 1947 which accompanied the creation of two independent dominions, India and Pakistan. The Dominion
of India is today the Republic of India, and the Dominion of Pakistan is today the Islamic Republic of Pakistan and the People's Republic of Bangladesh. The
partition involved the division of two provinces, Bengal and the Punjab, based on district-wise Hindu or Muslim majorities. The boundary demarcating India and
Pakistan became known as the Radcliffe Line. It also involved the division of the British Indian Army, the Royal Indian Navy, the Indian Civil Service, the
railways, and the central treasury, between the two new dominions. The partition was set forth in the Indian Independence Act 1947 and resulted in the
dissolution of the British Raj, as the British government there was called. The two self - governing countries of Pakistan and India legally came into existence
at midnight on 14 -- 15 August 1947.
</item 24>

<item 25>
Tunisia
Numerous civilizations and peoples have invaded, migrated to, or have been assimilated into the population over the millennia, with influences of population
from Phoenicians/Carthaginians, Romans, Vandals, Arabs, Spaniards, Ottoman Turks and Janissaries, and French. There was a continuing inflow of nomadic Arab
tribes from Arabia.After the Reconquista and expulsion of non-Christians and Moriscos from Spain, many Spanish Muslims and Jews also arrived. According to
Matthew Carr, "As many as eighty thousand Moriscos settled in Tunisia, most of them in and around the capital, Tunis, which still contains a quarter known as
Zuqaq al-Andalus, or Andalusia Alley."
</item 25>

<item 26>
Germany
Most of the Muslims are Sunnis and Alevites from Turkey, but there are a small number of Shi'ites, Ahmadiyyas and other denominations.Other religions comprising
less than one per cent of Germany's population are Buddhism with 270,000 adherents, Judaism with 200,000 adherents, and Hinduism with some 100,000 adherents.
All other religious communities in Germany have fewer than 50,000 adherents each.
</item 26>

<item 27>
Permanent Settlement
The Permanent Settlement was introduced first in Bengal and Bihar, and then in the south district of Madras and Varanasi. The system eventually spread all over
northern India by a series of regulations dated 1 May 1793. These regulations remained in place until the Charter Act of 1833. The other two systems prevalent
in India were The Ryotwari System and The Mahalwari System.
</item 27>

<item 28>
History of India
Muslim rule started in parts of north India in the 13th century when the Delhi Sultanate was founded in 1206 CE by the Central Asian Turks. The Delhi Sultanate
ruled the major part of northern India in the early 14th century, but declined in the late 14th century when several powerful Hindu states such as the
Vijayanagara Empire, Gajapati Kingdom, Ahom Kingdom, as well as Rajput dynasties and states, such as Mewar dynasty, emerged. The 15th century saw the emergence
of Sikhism. In the 16th century, Mughals came from Central Asia and gradually covered most of India. The Mughal Empire suffered a gradual decline in the early
18th century, which provided opportunities for the Maratha Empire, Sikh Empire and Mysore Kingdom to exercise control over large areas of the subcontinent.
</item 28>

<item 29>
Hinduism in India
Hinduism is the largest religion in India, with 81.2% of the population identifying themselves as Hindus, that accounts for 1.2 billion Hindus in India as of
National Census of India, while 12.2% of the population follow Islam and the remaining 6.6% adhere to other religions (such as Christianity, Sikhism, Buddhism,
Jainism, various indigenous ethnically - bound faiths, Atheism and Irreligion). The vast majority of Hindus in India belong to Shaivite and Vaishnavite
denominations. India is one of the three countries in the world (Nepal and Mauritius being the other two) where Hinduism is the majority.
</item 29>

<item 30>
Sabaka
Sabaka is a 1954 American adventure film written, directed and co-produced by Frank Ferrin that was shot on location in India. Ferrin also produced and directed
the television show "Andy's Gang" where Nino Marcel as Gunga Ram's series of Indian adventures appeared on the show. The film was originally released as The
Hindu in 1953.
</item 30>

<item 31>
Union territory
A union territory is a type of administrative division in the Republic of India. Unlike states, which have their own elected governments, union territories are
ruled directly by the Union Government (central government), hence the name ``union territory ''. Union territories in India qualify as federal territories, by
definition.
</item 31>

<item 32>
God
In Hinduism, Brahman is often considered a monistic deity. Other religions have names for God, for instance, Baha in the Bahá'í Faith, Waheguru in Sikhism, and
Ahura Mazda in Zoroastrianism.
</item 32>

<item 33>
Greeks
Danuna". It is also possible that the name Danaans is pre-Greek. A country Danaja with a city Mukana (propaply: Mycenea) is mentioned in inscriptions from Egypt
from Amenophis III (1390-1352 BC), Thutmosis III (1437 BC).
</item 33>

<item 34>
Politics of India
There are two types of political parties in India - National Party and Regional / State party. Every political party must bear a symbol and must be registered
with the Election Commission of India. Symbols are used in Indian political system as an identity of political parties and so that illiterate people can also
vote by recognizing symbols of party.
</item 34>

<item 35>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 35>

<item 36>
History of India
The Shunga rulers helped to establish the tradition of royal sponsorship of learning and art. The script used by the empire was a variant of Brahmi and was used
to write the Sanskrit language. The Shunga Empire played an imperative role in patronizing Indian culture at a time when some of the most important developments
in Hindu thought were taking place.
</item 36>

<item 37>
2011 Census of India
As per 2011 census, six major faiths - Hindus, Muslims, Christians, Sikhs, Buddhists, Jains make up over 99.4% of India's 1.21 billion population, while`` other
religions, persuasions'' (ORP) count is 8.2 million. Among the ORP faiths, six faiths - 4.957 million - strong Sarnaism, 1.026 million - strong Gond, 506,000 -
strong Sari, Donyi - Polo (302,000) in Arunachal Pradesh, Sanamahism (222,000) in Manipur, Khasi (138,000) in Meghalaya dominate. Maharashtra is having the
highest number of atheists in the country with 9,652 such people, followed by Kerala.
</item 37>

<item 38>
Hinduism in Singapore
Hindu religion and culture in Singapore can be traced back to the 7th century AD, when Temasek was a trading post of Hindu-Buddhist Srivijaya empire. A
millennium later, a wave of immigrants from southern India were brought to Singapore, mostly as coolies and indentured labourers by the British East India
Company and colonial British Empire. As with Malay peninsula, the British administration sought to stabilise a reliable labour force in its regional plantation
and trading activities; it encouraged Hindus to bring family through the "kangani" system of migration, settle, build temples and segregated it into a community
that later became Little India.
</item 38>

<item 39>
ISO 3166-2:IN
ISO 3166-2:IN is the entry for India in ISO 3166-2, part of the ISO 3166 standard published by the International Organization for Standardization (ISO), which
defines codes for the names of the principal subdivisions (e.g., provinces or states) of all countries coded in ISO 3166-1.
</item 39>

<item 40>
God
There are many names for God, and different names are attached to different cultural ideas about God's identity and attributes. In the ancient Egyptian era of
Atenism, possibly the earliest recorded monotheistic religion, this deity was called Aten, premised on being the one "true" Supreme Being and Creator of the
Universe. In the Hebrew Bible and Judaism, "He Who Is", "I Am that I Am", and the tetragrammaton YHWH are used as names of God, while Yahweh and Jehovah are
sometimes used in Christianity as vocalizations of YHWH. In the Christian doctrine of the Trinity, God, consubstantial in three persons, is called the Father,
the Son, and the Holy Spirit. In Judaism, it is common to refer to God by the titular names Elohim or Adonai, the latter of which is believed by some scholars
to descend from the Egyptian Aten. In Islam, the name Allah, "Al-El", or "Al-Elah" ("the God") is used, while Muslims also have a multitude of titular names for
God. In Hinduism, Brahman is often considered a monistic deity.
</item 40>

<item 41>
History of India
Classical India refers to the period when much of the Indian subcontinent was reunited under the Gupta Empire (c. 320–550 CE). This period has been called the
Golden Age of India and was marked by extensive achievements in science, technology, engineering, art, dialectic, literature, logic, mathematics, astronomy,
religion, and philosophy that crystallized the elements of what is generally known as Hindu culture. The Hindu-Arabic numerals, a positional numeral system,
originated in India and was later transmitted to the West through the Arabs. Early Hindu numerals had only nine symbols, until 600 to 800 CE, when a symbol for
zero was developed for the numeral system. The peace and prosperity created under leadership of Guptas enabled the pursuit of scientific and artistic endeavors
in India.
</item 41>

<item 42>
Culture of India
According to the 2011 census, 79.8% of the population of India practice Hinduism. Islam (14.2%), Christianity (2.3%), Sikhism (1.7%), Buddhism (0.7%) and
Jainism (0.4%) are the other major religions followed by the people of India. Many tribal religions, such as Sarnaism, are found in India, though these have
been affected by major religions such as Hinduism, Buddhism, Islam and Christianity. Jainism, Zoroastrianism, Judaism, and the Bahá'í Faith are also influential
but their numbers are smaller. Atheism and agnostics also have visible influence in India, along with a self-ascribed tolerance to other faiths. According to a
study conducted by the Pew Research Centre, India will have world's largest populations of Hindus and Muslims by 2050. India is expected to have about 311
million Muslims making up around 19–20% of the population and yet about 1.3 billion Hindus are projected to live in India comprising around 76% of the
population.
</item 42>

<item 43>
British Raj
The British Raj (/ rɑːdʒ /; from rāj, literally, ``rule ''in Hindustani) was the rule by the British Crown in the Indian subcontinent between 1858 and 1947. The
rule is also called Crown rule in India, or direct rule in India. The region under British control was commonly called British India or simply India in
contemporaneous usage, and included areas directly administered by the United Kingdom, which were collectively called British India, and those ruled by
indigenous rulers, but under British tutelage or paramountcy, and called the princely states. The de facto political amalgamation was also called the Indian
Empire and after 1876 issued passports under that name. As India, it was a founding member of the League of Nations, a participating nation in the Summer
Olympics in 1900, 1920, 1928, 1932, and 1936, and a founding member of the United Nations in San Francisco in 1945.
</item 43>

<item 44>
Egypt
Although Egypt was a majority Christian country before the 7th Century, after Islam arrived, the country was slowly Islamified to become a majority Muslim
country. Egypt emerged as a centre of politics and culture in the Muslim world. Under Anwar Sadat, Islam became the official state religion and Sharia the main
source of law. It is estimated that 15 million Egyptians follow Native Sufi orders, with the Sufi leadership asserting that the numbers are much greater as many
Egyptian Sufis are not officially registered with a Sufi order.
</item 44>

<item 45>
Zhejiang
Islam arrived 1,400 years ago in Zhejiang. Today Islam is practiced by a small number of people including virtually all the Hui Chinese living in Zhejiang.
Another religion present in the province is She shamanism (practiced by She ethnic minority).
</item 45>

<item 46>
Banna (Battagram)
Banna is a town, and one of twenty union councils in Battagram District in the Khyber Pakhtunkhwa province of Pakistan.
</item 46>

<item 47>
History of India
The subsequent Slave dynasty of Delhi managed to conquer large areas of northern India, while the Khilji dynasty conquered most of central India but were
ultimately unsuccessful in conquering and uniting the subcontinent. The Sultanate ushered in a period of Indian cultural renaissance. The resulting
"Indo-Muslim" fusion of cultures left lasting syncretic monuments in architecture, music, literature, religion, and clothing. It is surmised that the language
of Urdu (literally meaning "horde" or "camp" in various Turkic dialects) was born during the Delhi Sultanate period as a result of the intermingling of the
local speakers of Sanskritic Prakrits with immigrants speaking Persian, Turkic, and Arabic under the Muslim rulers. The Delhi Sultanate is the only Indo-Islamic
empire to enthrone one of the few female rulers in India, Razia Sultana (1236–1240).
</item 47>

<item 48>
Jana Gana Mana
Jana Gana Mana is the national anthem of India. It is composed in Bengali by poet Rabindranath Tagore.. The composition consisting of the words and music of the
first stanza of the late poet Rabindra Nath Tagore's song known as ``Jana Gana Mana ''is the National Anthem of India.
</item 48>

<item 49>
Islam by country
About 15% of Muslims reside in Sub-Saharan Africa, and sizeable Muslim communities are also found in the Americas, China, Russia, and Europe.Western Europe
hosts many Muslim immigrant communities where Islam is the second-largest religion after Christianity, where it represents 6% of the total population or 24
million people. Converts and immigrant communities are found in almost every part of the world.
</item 49>

<item 50>
Muslim world
More than 20% of the world's population is Muslim. Current estimates conclude that the number of Muslims in the world is around 1,5 billion. Muslims are the
majority in 49 countries, they speak hundreds of languages and come from diverse ethnic backgrounds. Major languages spoken by Muslims include Arabic, Urdu,
Bengali, Punjabi, Malay, Javanese, Sundanese, Swahili, Hausa, Fula, Berber, Tuareg, Somali, Albanian, Bosnian, Russian, Turkish, Azeri, Kazakh, Uzbek, Tatar,
Persian, Kurdish, Pashto, Balochi, Sindhi and Kashmiri, among many others.
</item 50>
=== END ITEM id=39b50c8e53667f69 ===

=== ITEM id=74669d2b409179f9 ===
Gold sentences and facts:
Sentence 0: The United States Naval Institute (USNI), based in Annapolis, Maryland, is a private, non-profit, professional military association that seeks to offer independent, nonpartisan forums for debate of national defense and security issues. In addition to publishing magazines and books, the Naval Institute holds several annual conferences.
  Fact 0.0: The United States Naval Institute (USNI) is based in Annapolis, Maryland.
  Fact 0.1: The USNI is a private, non-profit, professional military association.
  Fact 0.2: The USNI seeks to offer independent, nonpartisan forums for debate of national defense and security issues.
  Fact 0.3: The Naval Institute publishes magazines and books.
  Fact 0.4: The Naval Institute holds several annual conferences.
Sentence 1: In the Shadow of Greatness is a 2012 book written by 33 members of the United States Naval Academy Class of 2002 and published by the United States Naval Institute. The authors describe how their lives were shaped by their experiences at the Academy, the September 11 attacks, and events following graduation.
  Fact 1.0: In the Shadow of Greatness is a 2012 book.
  Fact 1.1: In the Shadow of Greatness was written by 33 members of the United States Naval Academy Class of 2002.
  Fact 1.2: In the Shadow of Greatness was published by the United States Naval Institute.
  Fact 1.3: The authors of In the Shadow of Greatness describe how their lives were shaped by their experiences at the Academy.
  Fact 1.4: The authors of In the Shadow of Greatness describe how their lives were shaped by the September 11 attacks.
  Fact 1.5: The authors of In the Shadow of Greatness describe how their lives were shaped by events following graduation.

Retrieved items:
<item 1>
The Shadowers
The Shadowers is a novel by Donald Hamilton first published in 1964, continuing the exploits of assassin Matt Helm. It was the seventh novel of the series.
</item 1>

<item 2>
Western Islands (publisher)
Western Islands is the publishing arm of the John Birch Society; it is located in Appleton, Wisconsin, USA, where the society has its headquarters.
</item 2>

<item 3>
In the Shadow of Greatness
In the Shadow of Greatness is a 2012 book written by 33 members of the United States Naval Academy Class of 2002 and published by the United States Naval
Institute. The authors describe how their lives were shaped by their experiences at the Academy, the September 11 attacks, and events following graduation.
</item 3>

<item 4>
The Revenge of the Shadow King
The Revenge of the Shadow King is the first volume of three books in the Grey Griffins series written in collaborative writing by American authors Derek Benz
and J.S. Lewis, and published by Orchard Books, an imprint of Scholastic Inc. The book follows the story of four friends who form The Order of the Grey Griffin.
</item 4>

<item 5>
Graph query row:
organization: United States Naval Institute
relationship: RELATED_TO
work: In the Shadow of Greatness
headquarters_location: Annapolis
</item 5>

<item 6>
Metropolis International
Metropolis International Group Limited, established in 1994, is a predominantly UK-based media and technology group specialising in business, consumer and
travel media including awards, events and websites, business software, and reward and benefit programmes. It currently has 300 employees and runs offices in
West London, Croydon, Bolton, Chester, Dublin, Acton and New York City. The company's headquarters are currently located in Acton, West London.
</item 6>

<item 7>
A Shadow on the Glass
The series follows the characters Llian, a brilliant chronicler from the College of Histories in Chanthed, and Karan, a young woman who owns the humble lands of
Gothryme. "A Shadow on the Glass" was published in 1998 by Penguin Books.
</item 7>

<item 8>
Tundra Publishing
Tundra Publishing was a Northampton, Massachusetts-based comic book publisher founded by Kevin Eastman in 1990. The company was founded to provide a venue for
adventurous, creator-owned work by talented cartoonists and illustrators. Its publications were noted in the trade for their high production values, including
glossy paper stock, full-color printing, and square binding. Tundra was one of the earlier creator-owned companies, before the formation of Image Comics and
Dark Horse Comics' Legends imprint.
</item 8>

<item 9>
The Shadow of Saganami
The Shadow of Saganami is a science fiction novel by American writer David Weber, published in 2004. Set in the Honorverse, it has been billed as the first in
the "Saganami Island" series, spun off from the main Honor Harrington series. The book debuted at #16 on "The New York Times" best seller list for hardcover
fiction.
</item 9>

<item 10>
Shadow Star
Shadow Star, known in Japan as , is a Japanese manga series created by Mohiro Kitoh, originally serialized in Kodansha's seinen magazine "Afternoon". The
Japanese name is an abbreviation of , which roughly translates to "Corpse of a Star; A Precious Child". In the United States, it was licensed by Dark Horse and
serialized in "Super Manga Blast!".
</item 10>
=== END ITEM id=74669d2b409179f9 ===
