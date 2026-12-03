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

=== ITEM id=b0d221768d131f03 ===
Gold sentences and facts:
Sentence 0: Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
  Fact 0.0: Scion is a marque of Toyota.
  Fact 0.1: Scion is discontinued.
  Fact 0.2: Scion started in 2003.
  Fact 0.3: Scion was designed as an extension of Toyota's efforts to appeal towards younger customers.
  Fact 0.4: The Scion brand primarily featured sports compact vehicles.
  Fact 0.5: The Scion brand's sports compact vehicles were primarily badge engineered from Toyota's international models.
  Fact 0.6: The Scion brand featured a simplified 'pure price' model.
  Fact 0.7: The Scion brand eschewed trim levels in favor of a single trim for each vehicle.
  Fact 0.8: The Scion brand offered a range of factory and aftermarket options for buyers to personalize their vehicle.
  Fact 0.9: The name 'Scion' means the descendant of a family or heir.
  Fact 0.10: The name 'Scion' refers to the brand's cars.
  Fact 0.11: The name 'Scion' refers to the brand's owners.
  Fact 0.12: Scion first soft launched in the United States at selected Toyota dealers in California.
  Fact 0.13: The soft launch was in June 2003.
  Fact 0.14: Scion expanded nationwide by February 2004.
  Fact 0.15: Scion expanded into Canada in 2010.
  Fact 0.16: Scion aimed to target the generation Y demographic.
  Fact 0.17: Scion primarily relied on guerrilla marketing techniques.
  Fact 0.18: Scion primarily relied on viral marketing techniques.
Sentence 1: VTEC (Variable Valve Timing & Lift Electronic Control) is a system developed by Honda to improve the volumetric efficiency of a four-stroke internal combustion engine, resulting in higher performance at high RPM, and lower fuel consumption at low RPM. The VTEC system uses two (or occasionally three) camshaft profiles and hydraulically selects between profiles. It was invented by Honda engineer Ikuo Kajitani. It is distinctly different from standard VVT (variable valve timing) systems which change only the valve timings and do not change the camshaft profile or valve lift in any way.
  Fact 1.0: VTEC is a system developed by Honda.
  Fact 1.1: VTEC stands for Variable Valve Timing & Lift Electronic Control.
  Fact 1.2: The VTEC system is designed to improve the volumetric efficiency of a four-stroke internal combustion engine.
  Fact 1.3: The VTEC system results in higher performance at high RPM.
  Fact 1.4: The VTEC system results in lower fuel consumption at low RPM.
  Fact 1.5: The VTEC system uses two (or occasionally three) camshaft profiles.
  Fact 1.6: The VTEC system hydraulically selects between camshaft profiles.
  Fact 1.7: The VTEC system was invented by Honda engineer Ikuo Kajitani.
  Fact 1.8: VTEC is distinctly different from standard VVT (variable valve timing) systems.
  Fact 1.9: Standard VVT systems change only the valve timings.
  Fact 1.10: Standard VVT systems do not change the camshaft profile or valve lift in any way.
Sentence 2: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 2.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 2.1: Toyota and Nissan (then known as Datsun) introduced larger cars.
  Fact 2.2: The larger cars included the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and the Datsun 810.
  Fact 2.3: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, power windows and central locking.
  Fact 2.4: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 2.5: A decade after the 1973 oil crisis, Honda, Toyota and Nissan opened US assembly plants.
  Fact 2.6: Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 2.7: Honda, Toyota and Nissan established luxury divisions Acura, Lexus and Infiniti, respectively.
  Fact 2.8: The luxury divisions were established to distinguish them from their mass-market brands.

Retrieved items:
<item 1>
GeminiJets
GeminiJets is a diecast model airplane manufacturer based in Las Vegas, Nevada, United States founded in 1998 under the name of SkyJets. The product line is
named GeminiJets, but ADI (Airliners Distributing Inc.) is the founding company holding the production licenses from airlines and aircraft manufacturers,
including but not limited to Boeing, Airbus, McDonnell Douglas, and Embraer. ADI makes and markets aircraft in several different scales.
</item 1>

<item 2>
Dell
Dell assembled computers for the EMEA market at the Limerick facility in the Republic of Ireland, and once employed about 4,500 people in that country. Dell
began manufacturing in Limerick in 1991 and went on to become Ireland's largest exporter of goods and its second-largest company and foreign investor. On
January 8, 2009, Dell announced that it would move all Dell manufacturing in Limerick to Dell's new plant in the Polish city of Łódź by January 2010. European
Union officials said they would investigate a €52.7million aid package the Polish government used to attract Dell away from Ireland. European Manufacturing
Facility 1 (EMF1, opened in 1990) and EMF3 form part of the Raheen Industrial Estate near Limerick. EMF2 (previously a Wang facility, later occupied by
Flextronics, situated in Castletroy) closed in 2002,[citation needed] and Dell Inc. has consolidated production into EMF3 (EMF1 now[when?] contains only
offices). Subsidies from the Polish government did keep Dell for a long time.
</item 2>

<item 3>
KCC Corporation
KCC Corporation (renamed from Kumkang Korea Chemicals Co., Ltd. on February 25, 2005) is a Korean chemical and auto parts manufacturer, headquartered in Seoul,
South Korea.
</item 3>

<item 4>
Delage
Delage was a French luxury automobile and racecar company founded in 1905 by Louis Delage in Levallois-Perret near Paris; it was acquired by Delahaye in 1935
and ceased operation in 1953.
</item 4>

<item 5>
LMV
LMV (Lidköping Mekaniska Verkstad) was a mechanical workshop in Lidköping, Sweden. They had plans for automobile production and in 1923 a prototype had been
made. The design was by Åke W Eklund. The car was impressive with its low weight (475 kg) and details well suited for the bad Swedish roads of the time. The car
was powered by a French four-cylinder CIMA engine with a Cozette carburettor. The car proved to be reliable, strong and with high acceleration. The plan was to
have various sub-contractors making the parts for the car and then having the parts assembled at the LMV plant. Via SKF Assar Gabrielsson, later founder of
Volvo, had many contacts with LMV, and it is possible that it was from LMV he got the idea to use several subcontractors.
</item 5>

<item 6>
List of best-selling automobiles
While references to verify the manufacturers' claims have been included, there is always the possibility of inaccuracy or hyperbole. Also note that a single
vehicle can be sold concurrently under several nameplates in different markets, as with for example the Nissan Sunny; in such circumstances manufacturers often
provide only cumulative units sold figures for all models. As a result, there is no definitive standard for measuring units sold; Volkswagen has claimed its
Beetle as the bestselling car in history as it did not substantially change throughout its production run. By contrast, Toyota has applied the Corolla nameplate
to 11 generations since 1966, which have sold over 40 million through July 2013.
</item 6>

<item 7>
HPD ARX-03
The HPD ARX-03a, ARX-03b, and ARX-03c are Le Mans Prototypes race cars developed by Honda Performance Development in 2012. The 03a model utilizes a Honda V8
engine for use in the LMP1 category, while the 03b uses a turbocharged V6 engine for the LMP2 category. Three teams have already announced their use of the
ARX-03 in the FIA World Endurance Championship and the American Le Mans Series, as well as at the 24 Hours of Le Mans. Muscle Milk Pickett Racing have purchased
an 03a for use in the American Le Mans Series, joined by two 03bs for Level 5 Motorsports. In the FIA World Endurance Championship, Strakka Racing and JRM
Racing will campaign a single 03a each, joined by a single-car 03b entry by Starworks Motorsport in LMP2.
</item 7>

<item 8>
Automotive industry
Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5
Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France
3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China
1,715,871
</item 8>

<item 9>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Manchester, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 9>

<item 10>
Ford Motor Company Assembly Plant
The Ford Richmond Plant, formally the Ford Motor Company Assembly Plant, in Richmond, California, was the largest assembly plant to be built on the West Coast
and its conversion to wartime production during World War II aided the United States' war effort. The plant is part of the Rosie the Riveter/World War II Home
Front National Historical Park and is listed on the National Register of Historic Places. It currently houses the National Park Service visitor center, several
private businesses and the Craneway Pavilion, an event venue.
</item 10>

<item 11>
Short Scion
The Short S.16 Scion and Scion II were 1930s British two-engine, cantilever monoplanes built by Short Brothers and (under licence) by Pobjoy Airmotors and
Aircraft Ltd. in Rochester, Kent between 1933 and 1937. Altogether 22 Scion/Scion II aircraft were built and they provided useful service to operators working
from small airstrips/water courses in many parts of the globe, including Europe, the Near and Middle East, Sierra Leone, Papua New Guinea and Australia. Many
were impressed into the RAF during the Second World War, providing pilot ferry services, anti-aircraft co-operation and radar calibration duties. Of the
civilian Scions, at least two were still operating in Australia in 1966, one having been re-engined with de Havilland Gipsy Minor engines.
</item 11>

<item 12>
Infiniti Kuraza
The Infiniti Kuraza is a concept car designed by Nissan, under the Infiniti brand at the Nissan Technical Center in Atsugi, Japan, headed by product design
director Kojii Nagano. It made its world debut in Detroit, at the 2005 North American International Auto Show. The Infiniti Kuraza ultimately never made it to
production.
</item 12>

<item 13>
Pierce Manufacturing
Pierce Manufacturing is an American, Appleton, Wisconsin-based manufacturer of custom fire and rescue apparatus and a wholly owned subsidiary of Oshkosh
Corporation. Pierce was acquired by Oshkosh in 1996 and is currently the largest fire apparatus company in the world. The company was founded in 1913 by
Humphrey Pierce and his son Dudley as the Pierce Auto Body Works Inc., and concentrated on building custom truck bodies for the Ford Model T. The first
production facility was designed in 1917 and enlarged in 1918 by architect Wallace W. DeLong. From the 1960s to the early 1980s, Pierce was primarily known for
building custom bodies on commercial and other manufacturer's custom chassis, and was considered an original equipment manufacturer (OEM).
</item 13>

<item 14>
Mercedes-Benz T2
The Mercedes-Benz T2 was a transporter manufactured by Daimler-Benz. The T2 is also known as the "Düsseldorf transporter", since it was built in Düsseldorf from
1967 on. The third series, built from 1996 at Ludwigsfelde, was branded the Mercedes-Benz Vario. Some T2s were assembled by Mercedes-Benz España in their
Alcobendas assembly plant.
</item 14>

<item 15>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Farnham, Surrey, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 15>

<item 16>
China Sunergy
China Sunergy () is a Chinese solar cell products manufacturer based in Nanjing, Jiangsu. The company specializes in creating solar cells from silicon wafers.
China Sunergy has a major customer base in China, but also sells their products internationally. On May 17 2007 the company began producing both monocrystalline
and multicrystalline silicon solar cells. In 2012 the annual production of the cells were 1 GW and PV modules 1.2 GW. After listing as a NASDAQ Company in 2007,
in 2013 May 23 China Sunergy opened its first international manufacturing base in Turkey. Turkey factory has the biggest solar cell and module capacity among
both in Turkey and Europe. CSUN currently is the only Chinese solar cells and module manufacturer with a manufacturing base in Europe. Located in Tuzla Free
Trade Zone, Istanbul, CSUN (Turkey) is in progress of building its second factory in Turkey within 2015. CSUN has been recognized as a Tier 1 module supplier by
the Bloomberg New Energy Finance (BENF) PV Module Maker Tiering System on 23 March 2014.
</item 16>

<item 17>
American Stores
American Stores Company was an American public corporation and a holding company which ran chains of supermarkets and drugstores in the United States from 1917
through 1999. The company was incorporated in 1917 when The Acme Tea Company merged with four small Philadelphia, Pennsylvania area grocery stores "(Childs,
George Dunlap, Bell Company," and "A House That Quality Built)" to form American Stores. In the following eight decades, the company would expand to 1,575 food
and drugstores in 38 states with $20 billion in annual sales in 1998.
</item 17>

<item 18>
General Motors EN-V
Designed for urban environments and around an extrapolation of the P.U.M.A. prototype announced by GM and Segway in 2009, the EN-V was unveiled at the joint GM
& SAIC pavilion at the Expo 2010 in Shanghai from 1 May through 31 October 2010. Three different vehicles are showcased, 笑 "Xiao" (Laugh), 骄 "Jiao" (Pride) and
妙 "Miao" (Magic).
</item 18>

<item 19>
Henry Ford
Although Ford did not invent the automobile or the assembly line, he developed and manufactured the first automobile that many middle-class Americans could
afford. In doing so, Ford converted the automobile from an expensive curiosity into a practical conveyance that would profoundly impact the landscape of the
20th century. His introduction of the Model T automobile revolutionized transportation and American industry. As the owner of the Ford Motor Company, he became
one of the richest and best-known people in the world. He is credited with "Fordism": mass production of inexpensive goods coupled with high wages for workers.
Ford had a global vision, with consumerism as the key to peace. His intense commitment to systematically lowering costs resulted in many technical and business
innovations, including a franchise system that put dealerships throughout most of North America and in major cities on six continents. Ford left most of his
vast wealth to the Ford Foundation and arranged for his family to control the company permanently.
</item 19>

<item 20>
VTEC
VTEC (Variable Valve Timing & Lift Electronic Control) is a system developed by Honda to improve the volumetric efficiency of a four-stroke internal combustion
engine, resulting in higher performance at high RPM, and lower fuel consumption at low RPM. The VTEC system uses two (or occasionally three) camshaft profiles
and hydraulically selects between profiles. It was invented by Honda engineer Ikuo Kajitani. It is distinctly different from standard VVT (variable valve
timing) systems which change only the valve timings and do not change the camshaft profile or valve lift in any way.
</item 20>

<item 21>
Acura EL
The Acura EL is a subcompact executive car that was built at Honda's Alliston, Ontario, plant, and also the first Acura built in Canada. The EL is a
badge-engineered Honda Civic with a higher level of features.
</item 21>

<item 22>
Janesville Assembly Plant
Janesville Assembly Plant is a former automobile factory owned by General Motors located in Janesville, Wisconsin. Opened in 1919, it was the oldest operating
GM plant when it was largely idled in December 2008, and ceased all remaining production on April 23, 2009. The demolition of the plant began in April 2018.
</item 22>

<item 23>
Nissan Fuga
The Nissan Fuga (Japanese: 日産・フーガ "Nissan Fūga") is a mid-size luxury sedan produced by Japanese automaker Nissan since October 2004. It is built on a wider,
stretched wheelbase version of the Nissan FM platform. After the Nissan Cima and Nissan President were discontinued in August 2010, the Fuga became Nissan's
flagship vehicle. In North America and Europe, the Fuga is sold as the second and third-generation Infiniti M (Q70 from 2014), where it has been the flagship of
the Infiniti luxury division of Nissan since 2006.
</item 23>

<item 24>
Norfolk Assembly
Norfolk Assembly was a Ford manufacturing plant that opened on April 20, 1925 on the Elizabeth River, near downtown Norfolk, Virginia -- closing in 2007.
</item 24>

<item 25>
Cellius
Cellius (株式会社セリウス "Kabushiki-Gaisha Seriusu"), located in Shibuya, Tokyo, was a computer game developer founded in 2007 as a venture between Sony and Bandai
Namco Holdings. The aim of the company is to "help take share from Microsoft Corp. and Nintendo Co." Sony hopes that the company will make up for the losses it
made during quarter two of its financial year. 'Father of the PlayStation' Ken Kutaragi was announced as CEO.
</item 25>

<item 26>
Peugeot
The Peugeot family of Valentigney, Montbéliard, Franche-Comté, France, began in the manufacturing business in the 19th century. In 1842, they added production
of coffee, pepper, and salt grinders. The company's entry into the vehicle market was by means of crinoline dresses, which used steel rods, leading to umbrella
frames, saw blades, chisels, wire wheels, and bicycles. Armand Peugeot introduced his "Le Grand Bi" penny-farthing in 1882, along with a range of other
bicycles. The company's logo, initially a lion walking on an arrow, symbolized the speed, strength and flexibility of the Peugeot saw blades. The car company
and bike company parted ways in 1926 but Peugeot bicycles continued to be built until very recently.
</item 26>

<item 27>
Scion bbX
The Scion bbX was first concept car to be revealed by Toyota for its daughter company, Scion. The concept was first shown at the New York International Auto
Show in 2003. As shown at the motor show, the bbX is very similar to the design of the Scion xB, sold for two generations from 2003 to 2015.
</item 27>

<item 28>
Wipac
Wipac is a British automotive engineering company based in Buckingham. The company resulted from a merger in 1941 of the British subsidiary of the American
Witherbee Igniter Company (Wico) and British spark plug manufacturer Pacy to become the Wico-Pacy in Bletchley before eventually becoming the Wipac brand which
became well known in the UK for car and motorbike accessories including driving lamps and windscreen wiper blades. Wipac moved to Buckingham in 1959 with 500
employees.
</item 28>

<item 29>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 29>

<item 30>
IPod
BMW released the first iPod automobile interface, allowing drivers of newer BMW vehicles to control an iPod using either the built-in steering wheel controls or
the radio head-unit buttons. Apple announced in 2005 that similar systems would be available for other vehicle brands, including Mercedes-Benz, Volvo, Nissan,
Toyota, Alfa Romeo, Ferrari, Acura, Audi, Honda, Renault, Infiniti and Volkswagen. Scion offers standard iPod connectivity on all their cars.
</item 30>

<item 31>
Aerojet
Aerojet was an American rocket and missile propulsion manufacturer based primarily in Rancho Cordova, California, with divisions in Redmond, Washington, Orange
and Gainesville in Virginia, and Camden, Arkansas. Aerojet was owned by GenCorp. In 2013, Aerojet was merged by GenCorp with the former Pratt & Whitney
Rocketdyne to form Aerojet Rocketdyne.
</item 31>

<item 32>
Toyopet Master
The Toyopet Master, introduced in January 1955, is a passenger car that was an update to the SF/RH model with a modernized body. As for its predecessor, it has
a ladder frame with leaf sprung front and rear axles. The Toyopet Master was an evolution of an earlier Toyota sedan called the Toyota SF/RH model (also known
as the Super), and was sold in parallel with the first Toyota Crown. The more conservative Master was introduced as a frugally equipped version meant for taxi
usage. The Master and Crown shared the same R-series engine, which produces in the Master. It was sold at a chain of Toyota Japan dealerships called "Toyota
Store", next to the more upscale Crown, which was intended as a private purchase alternative to the Master.
</item 32>

<item 33>
National Car Test
The National Car Test (the NCT) was introduced in 2000, since when all cars four years and older must undergo an NCT. The NCT due date is calculated by
reference to the date of first registration of the car, with tests due every two years for cars younger than 10 years. Annual Testing was introduced in June
2011 and is now a legal requirement for vehicles that present for their 10th anniversary test and each subsequent test. Vehicles can be inspected up to 90 days
in advance of the anniversary of the registration date. The waiting lists have proven to be long, with the 'priority list' taking in excess of a month.
</item 33>

<item 34>
Russell Motor Car Company
The Russell Motor Car Company was an automobile manufacturer in Toronto, Canada, that produced cars from 1904 to 1916. The company is considered to have
produced Canada's first successful automobile.
</item 34>

<item 35>
Securus
The Securus was a German automobile manufactured only in 1906. A two-speed tricar, it was built in Berlin by Max Ortmann.
</item 35>

<item 36>
Litton Industries
Litton Industries was a large defense contractor in the United States named after inventor Charles Litton, Sr., bought by the Northrop Grumman Corporation in
2001.
</item 36>

<item 37>
Toyota Racing Development
Toyota Racing Development (also known by its abbreviation TRD) is the in - house tuning shop for all Toyota, Lexus and formerly Scion cars. TRD is responsible
both for improving street cars for more performance and supporting Toyota's racing interests around the world. TRD produces various tuning products and
accessories, including performance suspension components, superchargers, and wheels. TRD parts are available through Toyota dealers, and are also available as
accessories on brand - new Toyotas and Scions. Performance parts for Lexus vehicles are now labeled as F - Sport and performance Lexus models are labeled F to
distinguish Lexus's F division from TRD.
</item 37>

<item 38>
American Chamber of Commerce Japan
The American Chamber of Commerce Japan (ACCJ) is a non-profit business organization consisting mainly of executives from American companies. Currently, the ACCJ
has members that represent over 1,000 companies with offices located in Tokyo, Nagoya and Osaka. Working closely with the governments of the United States and
Japan, business organizations and others, the ACCJ actively promotes activities that help achieve its mission of further developing commerce between the United
States and Japan.
</item 38>

<item 39>
Toyota Automobile Museum
The is a large museum showcasing Toyota's storied past. It is a large complex located in Nagakute city, a city close to Nagoya, Japan.
</item 39>

<item 40>
Nissan Rogue
The Nissan Rogue is a compact crossover SUV produced by the Japanese automaker Nissan. It made its debut in October 2007 for the 2008 model year. The current
model, the second generation launched in 2013, is the North American version of the Nissan X-Trail. It is currently Nissan's best - selling vehicle in the
United States.
</item 40>

<item 41>
Datsun 1500, 1600, 2000 Roadster
The Datsun 1500/1600/2000 Roadster, also known as the Datsun Fairlady in certain markets, is a sports car produced by Datsun in Japan from 1961 to 1970. It made
its debut at the Tokyo Motor show in 1961, several months before the roll-out of the MGB.
</item 41>

<item 42>
Boeing South Carolina
Boeing South Carolina (previously Boeing Charleston) is an assembly site for Boeing's Commercial Airplanes division, located in North Charleston, South
Carolina. The site is the major manufacturing, assembly and delivery site for Boeing commercial aircraft in the eastern United States and is one of the largest
employment centers in the state. The site currently serves as one of two final assembly and delivery points for the Boeing 787 Dreamliner. The site has seen
rapid investment and growth since Boeing made a number of purchases in 2008 and 2009 from its former suppliers Vought and Global Aeronautica who had factories
there. The Boeing South Carolina Delivery Center, a 57,920 - square - foot (5,381 m) facility, opened on Nov. 12, 2011, and delivers South Carolina - built 787s
to customers from around the world. As of September 28, 2017 the site employs 6,943 workers and contractors
</item 42>

<item 43>
AMC Gremlin
The AMC Gremlin (also American Motors Gremlin) is an American subcompact automobile introduced in 1970, manufactured and marketed in a single, two-door body
style in America (1970-1978) by American Motors Corporation (AMC) — as well as in Mexico (1974-1978) by AMC's Vehículos Automotores Mexicanos (VAM) subsidiary.
</item 43>

<item 44>
Miller Brewing Company
The Miller Brewing Company is an American beer brewing company headquartered in Milwaukee, Wisconsin. The company has brewing facilities in Albany, Georgia;
Chippewa Falls, Wisconsin; Fort Worth, Texas; Irwindale, California; Milwaukee, Wisconsin; and Trenton, Ohio. On July 1, 2008, SABMiller formed MillerCoors, a
joint venture with rival Molson Coors to consolidate the production and distribution of its products in the United States, with each parent company's corporate
operations and international operations to remain separate and independent of the joint venture.
</item 44>

<item 45>
Acura ZDX
The Acura ZDX is a mid-size luxury crossover SUV developed by Honda for its upmarket brand Acura. The car was originally scheduled to be called the Acura MSX.
The ZDX debuted at the 2009 New York International Auto Show on April 8, 2009. The vehicle was also the first to be completely designed at Acura's southern
California design studio in Torrance.
</item 45>

<item 46>
Genesis Motor
Genesis Motors is the luxury vehicle division of the South Korean vehicle manufacturer Hyundai Motor Group. Initially envisioned along with the plan for
Hyundai's new luxury sedan Hyundai Genesis in 2004, the Genesis brand was officially announced as a standalone marque on 4 November 2015.
</item 46>

<item 47>
Chevrolet Astro
Chevrolet Astro / GMC Safari Overview Manufacturer General Motors Also called GMC Safari Production 1985 -- 2005 Assembly Baltimore Assembly, Baltimore,
Maryland Body and chassis Class Van Body style 3 - door cargo van 3 - door passenger van Layout Front engine, Rear - wheel drive / All - wheel drive Powertrain
Transmission 4 - speed Automatic 4 - speed Manual 5 - speed manual Chronology Successor Chevrolet Uplander (Astro, passenger van) Chevrolet Traverse (Astro,
passenger van) GMC Acadia (Safari, passenger van) Chevrolet City Express (Astro and Safari, cargo van) Chevrolet Express (Astro and Safari, both cargo and
passenger)
</item 47>

<item 48>
Katsuaki Watanabe
Watanabe, who earned a degree in economics from Tokyo's Keio University, joined Toyota upon graduating from that university in 1964.
</item 48>

<item 49>
Datsun Sports
The Datsun Sports (called Datsun Fairlady in the Japanese and Australian markets), was a series of roadsters produced by Nissan in the 1960s. The series was a
predecessor to the Z-car in the Fairlady line, and offered a competitor to the European MG, Triumph, Fiat and Alfa Romeo sports cars. The line began with the
1959 S211 and continued through 1970 with the SP311 and SR311 lines.
</item 49>

<item 50>
Infiniti J30
The Infiniti J30, or Nissan Leopard J Ferie in Japan, was a rear wheel drive luxury car. The J30 went into production on April 7, 1992 as a 1993 model to
replace the M30 (which was a coupe), and was launched in the United States after its competitor, the Lexus GS. The car was designed to slot between the smaller
G20 and the larger Q45, as Infiniti's first mid-size sedan to compete directly with the Acura Legend. Also, it was fairly small but featured rounded styling
uncharacteristic of the crowded executive car class, that is now reminiscent of a four-door coupé. Chief designer for the J30 was Jerry Hirshberg, president of
Nissan Design International (NDI) and exterior designer Doug Wilson in 1988-1989. Design work was frozen in 1989. In a promotional video produced in 1994, it
was referred to as a "personal luxury sedan" as attempt to define it as a four-door coupé. It has the round looks of the Nissan Altima/Bluebird U13.
</item 50>

<item 51>
Harley-Davidson
In 1981, AMF sold the company to a group of 13 investors led by Vaughn Beals and Willie G. Davidson for $80 million. Inventory was strictly controlled using the
just - in - time system.
</item 51>

<item 52>
Scion xB
The Scion xB is a compact car (subcompact car in its first generation) made by Toyota for the United States market and sold under their youth-oriented Scion
brand. It is a box-shaped, 5-door hatchback.
</item 52>

<item 53>
Toyota
From September 1947, Toyota's small - sized vehicles were sold under the name ``Toyopet ''(トヨペット). The first vehicle sold under this name was the Toyopet SA,
but it also included vehicles such as the Toyopet SB light truck, Toyopet Stout light truck, Toyopet Crown, Toyopet Master, and the Toyopet Corona. The word``
Toyopet (Japanese article)'' was a nickname given to the Toyota SA due to its small size, as the result of a naming contest the Toyota Company organized in
1947. However, when Toyota eventually entered the American market in 1957 with the Crown, the name was not well received due to connotations of toys and pets.
The name was soon dropped for the American market, but continued in other markets until the mid-1960s.
</item 53>

<item 54>
TorqueFlite
TorqueFlite (also seen as Torqueflite) is the trademarked name of Chrysler Corporation's automatic transmissions, starting with the three-speed unit introduced
late in the 1956 model year as a successor to Chrysler's two-speed PowerFlite. In the 1990s, the TorqueFlite name was dropped in favor of alphanumeric
designations, although the latest ZF-based transmissions with the 8-speed automatic has revived the name.
</item 54>

<item 55>
Datsun
Datsun (, ) is an automobile brand owned by Nissan. Datsun's original production run began in 1931. From 1958 to 1986, only vehicles exported by Nissan were
identified as Datsun. By 1986 Nissan had phased out the Datsun name, but re-launched it in June 2013 as the brand for low-cost vehicles manufactured for
emerging markets.
</item 55>

<item 56>
Scion Fuse
The Scion Fuse is a concept car created under one of Toyota's brands, Scion. The Fuse was built by Five Axis Models in Huntington Beach, CA with assistance from
MillenWorks. It was first introduced at the 2006 New York International Auto Show. According to Scion, the Fuse is a 2-door coupe with 4 seats and swan doors
for clearer ground clearance.
</item 56>

<item 57>
Samcor
Ford South Africa was based in Port Elizabeth (now part of the Eastern Cape province) and had been operating since 1923. In the early 1980s, it had both a
vehicle assembly plant and an engine plant in Struandale, together with an older assembly plant in Neave. After the merger with Sigma and the formation of
Samcor, the engine plant continued to be operated by Samcor and in 2015 is still operating under Ford ownership. Both the assembly plants were closed and all
vehicle production transferred to Samcor's Silverton Assembly Plant in Pretoria. The Struandale assembly plant was subsequently sold to Delta Motor Corporation
(General Motors).
</item 57>

<item 58>
Ensign Manufacturing Company
Ensign Manufacturing Company, founded as Ensign Car Works in 1872, was a railroad car manufacturing company based in Huntington, West Virginia. In the 1880s and
1890s Ensign's production of wood freight cars made the company one of the three largest sawmill operators in Cabell County. In 1899, Ensign and twelve other
companies were merged to form American Car and Foundry Company.
</item 58>

<item 59>
Brunswick Boat Group
The Brunswick Boat Group, headquartered in Knoxville, Tennessee, United States, is the largest maker of pleasure boats in the world. The company's net sales
were US$1.7 billion in 2008, and US$1.0 billion in 2012. The Boat Group makes Sea Ray, Bayliner and Meridian pleasure boats; Boston Whaler offshore fishing
boats; and Crestliner, Cypress Cay, Harris (formerly FloteBote), Lowe, Lund, Princecraft fishing, deck and pontoon boats. Brunswick is one of the largest boat
makers by units in Europe, with Quicksilver, Uttern and Valiant boat brands. In New Zealand, Brunswick also owns the Rayglass boat brand. Brunswick markets its
specialty boats through Brunswick Commercial and Government Products. Attwood and Kellogg boat parts and accessories, once a part of the group, are now a part
of the Mercury Marine group.
</item 59>

<item 60>
Automeccanica
Automeccanica was a Greek automobile producing company. Founded in 1979, it was one of the companies that produced the "passenger-utility" type of vehicle
popular in Greece at the time for tax categorization reasons. Its creators were former executives of "Autokinitoviomihania Ellados" (meaning 'Greek Car
Industry') a company founded in 1975 to also produce vehicles of this type – it assembled Italian Fissore models based on Fiat products, as well as other Fiat
models and variants. Automeccanica followed a different path, building the "Zebra" model, a passenger-utility car based on the "Daihatsu Charade", as well as
assembling the "Charade" itself. In 1985, when the law favoring the "Zebra"-type vehicles changed, Automeccanica stopped its production (after about 2,000 units
had been built) and started licence production of the Soviet Lada Niva model, while it developed its own cabrio-version of the car.
</item 60>

<item 61>
Honda Civic Hybrid
The two spark plugs in each cylinder can fire either sequentially or simultaneously, enabling more efficient burning during lean - burn mode and more often lean
- burn operation. The engine can operate at a lean 22: 1 air - to - fuel ratio more than 60 percent of the time on a flat road. The VTEC cylinder idling system
of the engine closes the valves in three of the four cylinders when the car is decelerating, reduces the power lost to the engine by 50 percent, and allows the
IMA to extract more electrical energy during braking. The rocker arms operating the intake and exhaust valves have two modes: valve - lift mode or idle mode.
They are engaged via a synchronizing piston. During deceleration, the synchro piston disengages the lift - mode rocker arm so that the valves remain at rest,
effectively sealing off the cylinder.
</item 61>

<item 62>
GOVECS
GOVECS GmbH, headquartered in Munich, Germany, manufactures a variety of electric vehicles distributed under its own brand or developed and produced for other
brands. Production of all vehicles takes place in the company’s own factory in Wroclaw, Poland. The main product line is one of electric scooters marketed to
private users as well as to fleet operators, such as delivery services, in a transport version under the GOVECS GO! brand. The company markets its GOVECS GO!
electric scooters in the US and 17 European countries. The core markets are Germany, France, Spain, and Portugal, as well as the Benelux countries. According to
the company, it delivers some 3.500 vehicles every year, pursuing a strong growth course.
</item 62>

<item 63>
Ford Motor Company Edgewater Assembly Plant
The Ford Motor Company Edgewater Assembly Plant was located in Edgewater, Bergen County, New Jersey, United States. The factory began operations in 1930 and was
closed in 1955, having been replaced by the Mahwah Assembly plant. The building was built in 1929 and added to the National Register of Historic Places on
September 15, 1983, located at 309 River Road. The building was torn down in 2006 and replaced with a residential development.
</item 63>

<item 64>
Lion (automobile)
The Lion was an automobile built in Adrian, Michigan, United States, by the Lion Motor Car Company from 1909-12. The Lion had a four-cylinder 40 hp engine, and
was available in at least three body types. The 1912 model cost $1,600 and came equipped with internal expanding brakes with drums of diameter. A fire in 1912
destroyed 150 cars in the factory, and the company never recovered and closed. Only two examples remain; one in a museum in Adrian, Michigan and another in
Australia.
</item 64>

<item 65>
Packard Automotive Plant
The Packard plant was opened in 1903 and at the time was considered the most modern automobile manufacturing facility in the world, with skilled craftsmen
involved in over eighty trades. The factory complex closed in 1958, though other businesses operated on the premises or used it for storage until the late
1990s.
</item 65>

<item 66>
Nissan Armada
On February 10, 2016, Nissan unveiled the second generation Armada at the Chicago Auto Show, and went on sale in August 2016 as a 2017 model. This version is
based on the Nissan Patrol and Infiniti QX80, and is assembled in Japan, except for the Endurance V8 engine, which is assembled in Decherd, Tennessee. The
Armada grew in length and width, but the wheelbase and height were moderately reduced. In addition to the Endurance V8, a seven - speed transmission was
introduced to improve fuel economy, acceleration and torque, along with an increase in horsepower from 317 to 390 hp at 5,200 rpm. The exterior moderately
differs from the updated Patrol, that was introduced in early 2014. As with the previous generation, the Armada continued to offer 2WD and 4WD and available in
SV, SL, and Platinum trims.
</item 66>

<item 67>
Super Nintendo Entertainment System
To compete with the popular Family Computer in Japan, NEC Home Electronics launched the PC Engine in 1987, and Sega Enterprises followed suit with the Mega
Drive in 1988. The two platforms were later launched in North America in 1989 as the TurboGrafx-16 and the Genesis respectively. Both systems were built on
16-bit architectures and offered improved graphics and sound over the 8-bit NES. However, it took several years for Sega's system to become successful. Nintendo
executives were in no rush to design a new system, but they reconsidered when they began to see their dominance in the market slipping.
</item 67>

<item 68>
BMW
BMW cars have been officially sold in the United States since 1956 and manufactured in the United States since 1994. The first BMW dealership in the United
States opened in 1975. In 2016, BMW was the twelfth highest selling brand in the United States.
</item 68>

<item 69>
Ford Corsair
The name Ford Corsair was used both for a car produced by Ford of Britain between 1963 and 1970 and for an unrelated Nissan based automobile marketed by Ford
Australia between 1989 and 1992.
</item 69>

<item 70>
Scion (automobile)
Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion
brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed
trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their
vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the
United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into
Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
</item 70>

<item 71>
1973 oil crisis
The crisis reduced the demand for large cars. Japanese imports, primarily the Toyota Corona, the Toyota Corolla, the Datsun B210, the Datsun 510, the Honda
Civic, the Mitsubishi Galant (a captive import from Chrysler sold as the Dodge Colt), the Subaru DL, and later the Honda Accord all had four cylinder engines
that were more fuel efficient than the typical American V8 and six cylinder engines. Japanese imports became mass-market leaders with unibody construction and
front-wheel drive, which became de facto standards.
</item 71>

<item 72>
James G. Sterchi
James Gilbert Sterchi (June 23, 1867 – December 9, 1932) was an American businessman, best known as the cofounder and head of the furniture wholesaler, Sterchi
Brothers Furniture Company. At its height, Sterchi Brothers was the world's largest furniture store chain, with sixty-five stores across the southeastern United
States and a worldwide customer base. In 1946, the company became the first Knoxville-based firm to be listed on the New York Stock Exchange. The company's
ten-story headquarters, now called Sterchi Lofts, stands prominently along Knoxville's skyline, and Sterchi's home in northern Knoxville, Stratford Mansion, is
listed on the National Register of Historic Places.
</item 72>

<item 73>
Infiniti Q45
The Infiniti Q45 is a full-size luxury car which was sold by Nissan's Infiniti brand from 1989 until 2006. It is a rear wheel drive, four-door sedan powered by
a V8 engine. Early generations were based on the automaker's Japanese-market flagship sedan, the Nissan President, while models produced after 1996 were based
on the slightly smaller Nissan Cima. Exports of the Q45 ceased after 2006, but the Cima continued to be sold in Japan until August 2010, when production of both
the Cima and President ended.
</item 73>

<item 74>
Nissan Actic
The Nissan Actic was a concept car design study by Nissan Design America in La Jolla, California, and presented at the 2004 North American International Auto
Show. The vehicle itself is a crossover SUV style, with smooth, bullet-shaped bodywork that looks vaguely like a small Nissan Murano.
</item 74>

<item 75>
Datsun Type 12
The 1933 Datsun Type 12 was a small car produced by the Nissan corporation. The name Datsun was used by DAT for their line of small cars. After the DAT
corporation was absorbed into Nissan, these cars continued to be produced, and the original model name was maintained. The Type 12 was basically similar to the
earlier 1932 Type 11, but had a larger engine.
</item 75>

<item 76>
Scion xD
The Scion xD is a five-door subcompact hatchback marketed in the U.S. and Canada by Japanese manufacturer Toyota beginning with the 2008 model year — replacing
the xA. The Scion xD and the second generation xB were first shown to the public on February 8, 2007 at the Chicago Auto Show. The xD appeared in Scion
showrooms in mid-2007 in the USA and in 2011 for Canada. The Scion xD was discontinued in 2014, and was succeeded by the Toyota C-HR in 2017.
</item 76>

<item 77>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 77>

<item 78>
TEMSA
TEMSA Global is a coach, bus and light truck manufacturer located in Adana, Turkey. The company is part of the Sabancı Group, a large Turkish industrial and
commercial conglomerate. TEMSA is a member of the Turkish Automotive Manufacturers Association. Temsa's Adana plant has an annual production capacity of 11,500
vehicles; 4,000 buses and coaches and 7,500 light trucks.
</item 78>

<item 79>
Levi Strauss & Co.
In 2002, the company closed its Valencia Street plant in San Francisco, which had opened the same year of the city's April 1906 earthquake. By the end of 2003,
the closure of Levi's last U.S. factory in San Antonio ended 150 years of jeans made in the USA. Production of a few higher - end, more expensive styles of
jeans resumed in the US several years later.
</item 79>

<item 80>
Chevrolet Opala
The Chevrolet Opala was a Brazilian executive car sold under the Chevrolet brand in South America from 1969 to 1992, by General Motors do Brasil. It was derived
from the German Opel Rekord Series C, Opel Commodore Series A, but used USA-sourced engines and a local design styling. Two four-cylinder engines: the Chevrolet
153ci 4-cylinder from Chevy II/Nova, which later got a new crankshaft stroke and cylinder bore, changing its size to 151ci (usually mistaken for the Pontiac
Iron Duke engine), and the six-cylinder 250 from the contemporary line of North American car/light truck production. GM manufactured about one million units
including the Opala sedan, Opala Coupé, and the station wagon variant, the Opala Caravan. It was replaced by the Chevrolet Omega in 1992, also an Opel spinoff.
It was the first passenger car built by GM in Brazil by the General Motors do Brasil division. A luxury version of the Opala was marketed as the Chevrolet
Diplomata.
</item 80>

<item 81>
Daihatsu Boon
The is a subcompact car produced by Japanese automaker Daihatsu since 2004, and also sold as the . The Passo is sold at "Toyota Corolla Store" Japanese
dealerships.
</item 81>

<item 82>
Cannondale Bicycle Corporation
The Cannondale Bicycle Corporation is an American division of Canadian conglomerate Dorel Industries that supplies bicycles. It is headquartered in Wilton,
Connecticut with manufacturing and assembly facilities in China.
</item 82>

<item 83>
Intrall
Intrall, or International Truck Alliance, is a Russo-British automotive company with headquarters in London, England, and manufacturing in Poland. At the end of
2003, the company acquired from Intrall Treasury factory of Daewoo Motor Poland in Lublin, then operating from January 2004 to 2007 years, called Intrall
Poland. Under the new production in 2005, FSC Lublin and Honker models were produced under the "Intrall" brand. In 2006 the company acquired the rights to
produce models of trucks of the Czech brand Praga. A brand-new commercial van/truck was developed called the "Intrall Lubo".
</item 83>

<item 84>
Datsun DC-3
The Datsun DC-3 was a lightweight automobile produced by Nissan and sold under the Datsun brand in 1952. The series was a predecessor to the Fairlady sports
cars, and succeeded the pre-war Road Star. It was powered by the 860 cc Nissan D10 straight-four engine which produced and could propel the DC-3 to . The side
badges read "Datsun 20" ("20" meaning 20PS). Leaf springs were used in the suspension, and a three-speed manual transmission was specified. Four people could
ride in the DC-3. Only 50 DC-3s were ever built; of these, 30 were sold (the remaining cars were converted back into trucks). A variant of the DC-3 was the
Datsun 5147 pickup.
</item 84>

<item 85>
Seattle
Prior to moving its headquarters to Chicago, aerospace manufacturer Boeing (#30) was the largest company based in Seattle. Its largest division is still
headquartered in nearby Renton, and the company has large aircraft manufacturing plants in Everett and Renton, so it remains the largest private employer in the
Seattle metropolitan area. Former Seattle Mayor Greg Nickels announced a desire to spark a new economic boom driven by the biotechnology industry in 2006. Major
redevelopment of the South Lake Union neighborhood is underway, in an effort to attract new and established biotech companies to the city, joining biotech
companies Corixa (acquired by GlaxoSmithKline), Immunex (now part of Amgen), Trubion, and ZymoGenetics. Vulcan Inc., the holding company of billionaire Paul
Allen, is behind most of the development projects in the region. While some see the new development as an economic boon, others have criticized Nickels and the
Seattle City Council for pandering to Allen's interests at taxpayers' expense. Also in 2006, Expansion Magazine ranked Seattle among the top 10 metropolitan
areas in the nation for climates favorable to business expansion.
</item 85>

<item 86>
General Electric
GE's history of working with turbines in the power-generation field gave them the engineering know-how to move into the new field of aircraft
turbosuperchargers.[citation needed] Led by Sanford Alexander Moss, GE introduced the first superchargers during World War I, and continued to develop them
during the Interwar period. Superchargers became indispensable in the years immediately prior to World War II, and GE was the world leader in exhaust-driven
supercharging when the war started. This experience, in turn, made GE a natural selection to develop the Whittle W.1 jet engine that was demonstrated in the
United States in 1941. GE ranked ninth among United States corporations in the value of wartime production contracts. Although their early work with Whittle's
designs was later handed to Allison Engine Company, GE Aviation emerged as one of the world's largest engine manufacturers, second only to the British company,
Rolls-Royce plc.
</item 86>

<item 87>
White Motor Company
The White Motor Company was an American automobile, truck, bus and agricultural tractor manufacturer from 1900 until 1980. The company also produced bicycles,
roller skates, automatic lathes, and sewing machines. Before World War II, the company was based in Cleveland, Ohio. White Diesel Engine Division in
Springfield, Ohio, manufactured diesel engine generators, which powered U.S. military equipment and infrastructure, namely Army Nike and Air Force Bomarc launch
complexes, and other guided missile installations and proving grounds, sections of SAGE and DEW Line stations, radars, combat direction centers and other ground
facilities of the U.S. aerospace defense ring, such as the Texas Towers.
</item 87>

<item 88>
Toyopet Master
The Toyopet Master range also included the Masterline RR16 pickup, the Masterline RR17 van and the Masterline RR19 double pickup (with two rows of seats). They
were introduced in November 1955, originally only as a single-cab pickup and a van. The double pickup was added in August 1956, around which time the engine was
upgraded to provide . These replaced the SG commercial models and were the first car-based trucks to enter production in Japan. The Masterline commercial models
were carried over after the discontinuation of the Master. They were built until replaced by a new Crown-based Masterline in March 1959, for the Toyota Store
sales channel. A smaller Coronaline version was also developed to be sold through Toyopet dealers.
</item 88>

<item 89>
American Thermos Bottle Company Laurel Hill Plant
The American Thermos Bottle Company Laurel Hill Plant, located in the Laurel Hill section of Norwich, Connecticut, in the United States, includes 11
contributing buildings and two other contributing structures. The original plant was built during 1912–13 and used a historic Italianate house as a company
office building. The plant was the primary factory where Thermos brand vacuum flask bottles were manufactured from 1913 to 1984. The plant is historically
significant to its connection to the Thermos Company and the history of Norwich. The complex is architecturally significant because it displays the adaptive use
of industrial mill design to new industry. It was added to the National Register of Historic Places in 1989.
</item 89>

<item 90>
Volvo Museum
The Volvo Museum is in Gothenburg, Sweden. It covers the development of Sweden's leading vehicle manufacturer Volvo, from the first ÖV 4 to the current cars,
trucks, buses and other products. The museum also has displays of Volvo Aero and Volvo Penta products, and many other exhibits, including the joint desk of
Assar Gabrielsson and Gustaf Larson from the pioneering years of the company.
</item 90>

<item 91>
Bristol Commercial Vehicles
Bristol Commercial Vehicles was a vehicle manufacturer located in Bristol, England. Most production was of buses but trucks and railbus chassis were also built.
</item 91>

<item 92>
Nissan Rogue
Nissan Rogue 2014 S AWD Overview Production 2013 -- present Assembly Smyrna, Tennessee, United States (Nissan USA) Designer Keisuke Otsuki Body and chassis
Platform Nissan CMF platform (CMF - CD) Related Nissan Rogue Nissan Qashqai Renault Koleos Powertrain Engine Petrol 2.0 L MR20DD 143 hp (106 kW) I4 (144 hp for
X-Trail Hybrid) 2.5 L QR25DE 170 hp (126 kW) I4 Diesel 2.0 L 177 bhp (130kW) I4) 1.6 L Y9M 130 bhp (96 kW) I4 Transmission 6 - speed manual 6 - speed automatic
CVT Dimensions Wheelbase 2,705 mm (106.5 in) Length 4,641 mm (182.7 in) Width 1,820 mm (71.65 in) Height 1,709 mm (67.3 in) Chronology Predecessor Nissan
Qashqai + 2 (7 passenger models only)
</item 92>

<item 93>
Seattle
Seattle remained the corporate headquarters of Boeing until 2001, when the company separated its headquarters from its major production facilities; the
headquarters were moved to Chicago. The Seattle area is still home to Boeing's Renton narrow-body plant (where the 707, 720, 727, and 757 were assembled, and
the 737 is assembled today) and Everett wide-body plant (assembly plant for the 747, 767, 777, and 787). The company's credit union for employees, BECU, remains
based in the Seattle area, though it is now open to all residents of Washington.
</item 93>

<item 94>
British Aerospace
The GEC merger to create a UK company compared to what would have been an Anglo-German firm, made the possibility of further penetration of the United States
(US) defence market more likely. The company, initially called "New British Aerospace", was officially formed on 30 November 1999 and known as BAE Systems.
</item 94>

<item 95>
Cinematronics
About 1987, Cinematronics was acquired by Tradewest and renamed the Leland Corporation and continued to make arcade and PC game software. Tradewest was bought
out by WMS in 1994 to become their console division.
</item 95>

<item 96>
Acura RDX
Second generation Acura RDX 2013 Acura RDX Overview Production Mar 2012 -- present Model years 2013 -- present Assembly East Liberty, Ohio, United States East
Liberty Auto Plant Powertrain Engine 3.0 L J30Y1 V6 (China Only) 3.5 L J35Y V6 Transmission 6 - speed automatic Dimensions Wheelbase 105.7 inches (9 foot 6
inches Length 183.7 inches (16 ft 7 inches Width 73 inches (6 foot 7 inches) Height 64.2 inches (5 foot 8 inches Curb weight 3,717 lb (1,686 kg) (FWD) 3,838 lb
(1,741 kg) (AWD)
</item 96>

<item 97>
Pontiac Firebird
Pontiac Firebird Trans Am Overview Manufacturer General Motors Production 1969 -- 2002 Body and chassis Class Pony car, Muscle car Body style 2 - door
convertible 1969, 1987 -- 1989 Pontiac sanctioned special edition, 1991 -- 1992, 1994 -- 2002 2 - door coupe 1969 -- 2002 Layout FR layout Platform F - body
</item 97>

<item 98>
Hyundai Trago
The Hyundai Trago (hangul:현대 트라고) is a line of heavy-duty commercial vehicle by Hyundai Motor Company in luxury commercial vehicle. The range was primarily
available as luxury cargo and dump truck, tractor. Its model truck name is 'Hyundai', but in USA and Canada it was known as Bering HD or Bering HDMX, and Korea
truck based it was known as Hyundai New Power Truck.
</item 98>

<item 99>
Chun Nan Jun
Chun Nan Jun (CNJ) is the common name for the company also called Ziyang Nanjun Automobile Co., Ltd and Sichuan Nanjun Automobile Co., Ltd; it is a Chinese
truck manufacturer based in Yanjiang, Ziyang, Sichuan, with over 3,200 employees. Ziyang Nanjun Automobile produces heavy, medium and light duty trucks and mini
trucks as well as large, medium and light buses. Annual production capacity is 150,000 automobiles presently, ranking the 19th in China's auto industry and the
second in China's commercial vehicle industry.
</item 99>

<item 100>
Automeccanica
In 1988 it acquired its former "father" company, "Autokinitoviomihania Ellados" and the latter's factory in Thiva. Automeccanica went out of the
car-construction business in 1995.
</item 100>
=== END ITEM id=b0d221768d131f03 ===

=== ITEM id=bb25d52ad91458e9 ===
Gold sentences and facts:
Sentence 0: The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s, leading to the American Revolution. The independent nation collected taxes on imports (``tariffs ''), whiskey, and (for a while) on glass windows. States and localities collected poll taxes on voters and property taxes on land and commercial buildings. There are state and federal excise taxes. State and federal inheritance taxes began after 1900, while the states (but not the federal government) began collecting sales taxes in the 1930s. The United States imposed income taxes briefly during the Civil War and the 1890s. In 1913, the 16th Amendment was ratified, permanently legalizing an income tax.
  Fact 0.0: The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s.
  Fact 0.1: The colonial protest against British taxation policy led to the American Revolution.
  Fact 0.2: The independent nation collected taxes on imports ('tariffs').
  Fact 0.3: The independent nation collected taxes on whiskey.
  Fact 0.4: The independent nation collected taxes on glass windows for a while.
  Fact 0.5: States and localities collected poll taxes on voters.
  Fact 0.6: States and localities collected property taxes on land and commercial buildings.
  Fact 0.7: There are state and federal excise taxes.
  Fact 0.8: State and federal inheritance taxes began after 1900.
  Fact 0.9: The states, but not the federal government, began collecting sales taxes in the 1930s.
  Fact 0.10: The United States imposed income taxes briefly during the Civil War.
  Fact 0.11: The United States imposed income taxes briefly during the 1890s.
  Fact 0.12: In 1913, the 16th Amendment was ratified.
  Fact 0.13: The 16th Amendment permanently legalized an income tax.
Sentence 1: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 1.0: In 1864, as feared by Jeremy F. Gilmer, Atlanta became the target of a major Union invasion.
  Fact 1.1: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 1.2: The battles in metropolitan Atlanta included the Battle of Peachtree Creek.
  Fact 1.3: The battles in metropolitan Atlanta included the Battle of Atlanta.
  Fact 1.4: The battles in metropolitan Atlanta included the Battle of Ezra Church.
  Fact 1.5: The battles in metropolitan Atlanta included the Battle of Jonesboro.
  Fact 1.6: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 1.7: Hood evacuated Atlanta after a five-week siege mounted by Union Gen. William Sherman.
  Fact 1.8: Hood ordered all public buildings and possible Confederate assets destroyed.
Sentence 2: "Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
  Fact 2.0: 'Dunn Dunn' was produced by Born Immaculate and DJ Pooh.
  Fact 2.1: 'Dunn Dunn' is the second single from Shawty Lo's debut solo album, 'Units in the City'.
  Fact 2.2: Part of Shawty Lo's third single, 'Foolish,' is played at the end of 'Dunn Dunn'.
  Fact 2.3: At the end of the 'Dunn Dunn' video, 'to be continued' is seen on the screen.
Sentence 3: The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L. The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
  Fact 3.0: The discography of Shawty Lo covers an American hip hop recording artist from Atlanta, Georgia.
  Fact 3.1: Shawty Lo embarked on his career with the Southern hip hop group D4L.
  Fact 3.2: The discography of Shawty Lo consists of one studio album.
  Fact 3.3: The discography of Shawty Lo consists of one posthumous album.
  Fact 3.4: The discography of Shawty Lo consists of 15 mixtapes.
  Fact 3.5: The discography of Shawty Lo consists of 20 singles, including 12 as a featured artist.

Retrieved items:
<item 1>
Blumberg
Doggererz mine was reopened and ore extracted once again from 1934 to 1942, the time of the National Socialist German Workers' Party, Nazi Germany. In Nazi
Germany itself and throughout German-occupied Europe the use of Forced labour under German rule during World War II was widespread, and Blumberg has a memorial
honoring these workers as also in Doggererz AG "Zwangsarbeiter" were used as miners.
</item 1>

<item 2>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 2>

<item 3>
History of Germany during World War I
During World War I, the German Empire was one of the Central Powers that lost the war. It began participation in the conflict after the declaration of war
against Serbia by its ally, Austria - Hungary. German forces fought the Allies on both the eastern and western fronts, although German territory itself remained
relatively safe from widespread invasion for most of the war, except for a brief period in 1914 when East Prussia was invaded. A tight blockade imposed by the
Royal Navy caused severe food shortages in the cities, especially in the winter of 1916 -- 17, known as the Turnip Winter. At the end of the war, Germany's
defeat and widespread popular discontent triggered the German Revolution of 1918 -- 19 which overthrew the monarchy and established the Weimar Republic.
</item 3>

<item 4>
Battle of Dunkirk
The Battle of Dunkirk was a military operation that took place in Dunkirk (Dunkerque), France, during the Second World War. The battle was fought between the
Allies and Nazi Germany. As part of the Battle of France on the Western Front, the Battle of Dunkirk was the defence and evacuation to Britain of British and
other Allied forces in Europe from 26 May to 4 June 1940.
</item 4>

<item 5>
Parker F. Dunn
Parker F. Dunn (August 8, 1890 – October 23, 1918) was an American soldier serving in the United States Army during World War I who received the Medal of Honor
for bravery.
</item 5>

<item 6>
Franco-Prussian War
While the republican government was amenable to war reparations or ceding colonial territories in Africa or in South East Asia to Prussia, Favre on behalf of
the Government of National Defense, declared on 6 September that France would not "yield an inch of its territory nor a stone of its fortresses." The republic
then renewed the declaration of war, called for recruits in all parts of the country and pledged to drive the German troops out of France by a guerre à
outrance. Under these circumstances, the Germans had to continue the war, yet could not pin down any proper military opposition in their vicinity. As the bulk
of the remaining French armies were digging-in near Paris, the German leaders decided to put pressure upon the enemy by attacking Paris. By September 15, German
troops reached the outskirts of the fortified city. On September 19, the Germans surrounded it and erected a blockade, as already established at Metz.
</item 6>

<item 7>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 7>

<item 8>
European theatre of World War I
Although considerable conflict took place outside Europe, the European theatre was the main theatre of operations during World War I and was where the war began
and ended. During the four years of conflict, battle was joined by armies of unprecedented size equipped with new mechanized technologies, leaving millions dead
or wounded.
</item 8>

<item 9>
Utrecht
The fortified city temporarily fell to the French invasion in 1672 (the Disaster Year); where the French invasion was only stopped west of Utrecht at the Old
Hollandic Waterline. In 1674, only two years after the French left, the centre of Utrecht was struck by a tornado. The halt to building before construction of
flying buttresses in the 15th century now proved to be the undoing of the central section of the cathedral of St Martin church which collapsed; creating the
current Dom square between the tower and choir. In 1713, Utrecht hosted one of the first international peace negotiations when the Treaty of Utrecht settled the
War of the Spanish Succession. Since 1723 Utrecht became the centre of the non-Roman Old Catholic Churches in the world.
</item 9>

<item 10>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 10>
=== END ITEM id=bb25d52ad91458e9 ===

=== ITEM id=36ae067812b3eb51 ===
Gold sentences and facts:
Sentence 0: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 0.0: Casa Loma is Spanish for 'Hill House'.
  Fact 0.1: Casa Loma is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 0.2: Casa Loma is now a historic house museum and landmark.
  Fact 0.3: Casa Loma was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt.
  Fact 0.4: The architect of Casa Loma was E. J. Lennox.
  Fact 0.5: E. J. Lennox designed several other city landmarks.
  Fact 0.6: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
Sentence 1: The Speckless Sky is an album by Jane Siberry. It was Siberry's highest-charting album on the Canadian charts and contains her biggest Top 40 hit, "One More Colour". The album's second single, "Map of the World (Part II)", was also a hit on Canada's adult contemporary charts.
  Fact 1.0: The Speckless Sky is an album by Jane Siberry.
  Fact 1.1: The Speckless Sky is Siberry's highest-charting album on the Canadian charts.
  Fact 1.2: The Speckless Sky contains Siberry's biggest Top 40 hit, 'One More Colour'.
  Fact 1.3: The second single from The Speckless Sky, 'Map of the World (Part II)', was also a hit on Canada's adult contemporary charts.
Sentence 2: Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto who has worked with artists like Nelly Furtado, Tori Amos and Jane Siberry. Fusing acoustic and electronic elements, his work is identifiable for its signature "warm" piano sound and live strings mixed with filtered synthesizers and other electronic manipulations . Besides production, Bradley is a solo recording artist. His debut album 'Deep Freeze' was released on UMI Records in 2006.
  Fact 2.0: Gavin Bradley is an award-winning Canadian singer-songwriter.
  Fact 2.1: Gavin Bradley is a producer based in Toronto.
  Fact 2.2: Gavin Bradley has worked with artists like Nelly Furtado, Tori Amos and Jane Siberry.
  Fact 2.3: Gavin Bradley's work fuses acoustic and electronic elements.
  Fact 2.4: Gavin Bradley's work is identifiable for its signature 'warm' piano sound and live strings mixed with filtered synthesizers and other electronic manipulations.
  Fact 2.5: Besides production, Gavin Bradley is a solo recording artist.
  Fact 2.6: Gavin Bradley's debut album, 'Deep Freeze', was released on UMI Records in 2006.

Retrieved items:
<item 1>
Bound by the Beauty
Bound By the Beauty is a 1989 album by Jane Siberry. It received better reviews than her previous album, "The Walking", and the title track received more
extensive radio airplay than Siberry had seen since "One More Colour" in 1985.
</item 1>

<item 2>
Casa Loma
Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum
and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other
city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
</item 2>

<item 3>
When I Was a Boy
When I Was a Boy is a 1993 album by Jane Siberry. Internationally, it is her most famous album. In Siberry's native Canada, however, the album was commercially
successful but not as big a hit as her 1985 album "The Speckless Sky".
</item 3>

<item 4>
York, Upper Canada
The Town of York was the second capital of the district of Upper Canada and the predecessor to Toronto (1834). It was established in 1793 by Lieutenant -
Governor John Graves Simcoe as a ``temporary ''location for the capital of Upper Canada, while he made plans to build a capital near today's London, Ontario.
Simcoe renamed the location York after Prince Frederick, Duke of York and Albany, George III's second son. Simcoe gave up his plan to build a capital at London,
and York became the permanent capital of Upper Canada on February 1, 1796. That year Simcoe returned to Britain and was temporarily replaced by Peter Russell.
</item 4>

<item 5>
The Speckless Sky
The Speckless Sky is an album by Jane Siberry. It was Siberry's highest-charting album on the Canadian charts and contains her biggest Top 40 hit, "One More
Colour". The album's second single, "Map of the World (Part II)", was also a hit on Canada's adult contemporary charts.
</item 5>

<item 6>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 6>

<item 7>
Scarborough Town Centre
The Scarborough Town Centre (STC) is a shopping mall in Toronto, Ontario, Canada. Central to the Scarborough City Centre in the former city of Scarborough, it
is adjacent to the Scarborough Centre station and Scarborough Centre Bus Terminal. It was constructed by Oxford Properties and opened in 1973 to become the
sixth largest shopping mall in Canada, fourth largest in Ontario and third in Toronto by retail space.
</item 7>

<item 8>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 8>

<item 9>
Sky Mirror
Sky Mirror is a public sculpture by artist Anish Kapoor. Commissioned by the Nottingham Playhouse, it is installed outside the theatre in Wellington Circus,
Nottingham, England. "Sky Mirror" is a -wide concave dish of polished stainless steel weighing and angled up towards the sky. Its surface reflects the
ever-changing environment.
</item 9>

<item 10>
A Day in the Life (Jane Siberry album)
A Day in the Life is an album by Jane Siberry, released in 1997. It was the second release on her own Sheeba Records label after leaving Reprise.
</item 10>
=== END ITEM id=36ae067812b3eb51 ===
