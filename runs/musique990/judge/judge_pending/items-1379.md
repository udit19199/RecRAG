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

=== ITEM id=240392b3121e2742 ===
Gold sentences and facts:
Sentence 0: The Scion xD is a five-door subcompact hatchback marketed in the U.S. and Canada by Japanese manufacturer Toyota beginning with the 2008 model year — replacing the xA. The Scion xD and the second generation xB were first shown to the public on February 8, 2007 at the Chicago Auto Show. The xD appeared in Scion showrooms in mid-2007 in the USA and in 2011 for Canada. The Scion xD was discontinued in 2014, and was succeeded by the Toyota C-HR in 2017.
  Fact 0.0: The Scion xD is a five-door subcompact hatchback.
  Fact 0.1: The Scion xD is marketed in the U.S. and Canada by Japanese manufacturer Toyota.
  Fact 0.2: The Scion xD has been marketed beginning with the 2008 model year.
  Fact 0.3: The Scion xD replaced the xA.
  Fact 0.4: The Scion xD and the second generation xB were first shown to the public on February 8, 2007.
  Fact 0.5: The Scion xD and the second generation xB were first shown at the Chicago Auto Show.
  Fact 0.6: The xD appeared in Scion showrooms in mid-2007 in the USA.
  Fact 0.7: The xD appeared in Scion showrooms in 2011 for Canada.
  Fact 0.8: The Scion xD was discontinued in 2014.
  Fact 0.9: The Scion xD was succeeded by the Toyota C-HR in 2017.
Sentence 1: A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales for the F - Sport variants starting in July of the same year.
  Fact 1.0: A facelift was designed through late 2010.
  Fact 1.1: The facelift was patented on 7 January 2011 under design registration number 001845801-0004.
  Fact 1.2: The facelift was unveiled at the March 2012 Geneva Motor Show.
  Fact 1.3: The facelift included new wheels, new interior colors, new head and tail lamps, and new grilles.
  Fact 1.4: The facelift introduced new LED running lights.
  Fact 1.5: The F Sport was introduced.
  Fact 1.6: The F Sport has a honeycomb grille, an 8-speed automatic transmission, and a unique sporty interior.
  Fact 1.7: In the US, the new model uses the Lexus Enform telematics system.
  Fact 1.8: The Lexus Enform telematics system in the US includes the Safety Connect SOS system and Shazam tagging.
  Fact 1.9: Sales began worldwide in April 2012 for the RX 350 and RX 450h.
  Fact 1.10: Sales of the F Sport variants started in July of 2012.
Sentence 2: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 2.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 2.1: Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810.
  Fact 2.2: The larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 2.3: The larger cars added these amenities without increasing the price of the vehicle.
  Fact 2.4: A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants.
  Fact 2.5: Honda, Toyota and Nissan established their luxury divisions Acura, Lexus and Infiniti, respectively.
  Fact 2.6: The luxury divisions were established to distinguish Honda, Toyota and Nissan from their mass-market brands.

Retrieved items:
<item 1>
Toyota Racing Development
Toyota Racing Development (also known by its abbreviation TRD) is the in - house tuning shop for all Toyota, Lexus and formerly Scion cars. TRD is responsible
both for improving street cars for more performance and supporting Toyota's racing interests around the world. TRD produces various tuning products and
accessories, including performance suspension components, superchargers, and wheels. TRD parts are available through Toyota dealers, and are also available as
accessories on brand - new Toyotas and Scions. Performance parts for Lexus vehicles are now labeled as F - Sport and performance Lexus models are labeled F to
distinguish Lexus's F division from TRD.
</item 1>

<item 2>
Lexus RX
A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the
March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F
Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform
telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales
for the F - Sport variants starting in July of the same year.
</item 2>

<item 3>
Scion Fuse
The Scion Fuse is a concept car created under one of Toyota's brands, Scion. The Fuse was built by Five Axis Models in Huntington Beach, CA with assistance from
MillenWorks. It was first introduced at the 2006 New York International Auto Show. According to Scion, the Fuse is a 2-door coupe with 4 seats and swan doors
for clearer ground clearance.
</item 3>

<item 4>
Renault FT
After the end of World War I, Renault FTs were exported to many countries (Belgium, Brazil, Czechoslovakia, Estonia, Finland, Iran, Japan, Lithuania, the
Netherlands, Poland, Romania, Spain, Switzerland, Turkey, and Yugoslavia). Renault FT tanks were used by most nations having armoured forces, generally as their
prominent tank type.
</item 4>

<item 5>
Pontiac Bonneville Special
The Pontiac Bonneville Special is a purpose-built concept car unveiled at the General Motors Motorama in 1954, the first 2-seater sports car Pontiac had ever
produced. Conceived by renowned designer Harley J. Earl and hand built by Homer C. LaGassey Jr. and Paul Gilland, the "Special" is a grand touring sport coupé
that incorporated innovative styling like a Plexiglas canopy with gull-wing windows on a sleek fiberglass body. The name "Bonneville" was meant to convey high
performance, inspired by a trip Earl had taken to Bonneville Salt Flats in Utah to observe speed trials there. It was the first GM vehicle to carry the name,
subsequently given to the Division's full-size performance car, the Bonneville, which carried it for 47 years.
</item 5>

<item 6>
Nissan Armada
On February 10, 2016, Nissan unveiled the second generation Armada at the Chicago Auto Show, and went on sale in August 2016 as a 2017 model. This version is
based on the Nissan Patrol and Infiniti QX80, and is assembled in Japan, except for the Endurance V8 engine, which is assembled in Decherd, Tennessee. The
Armada grew in length and width, but the wheelbase and height were moderately reduced. In addition to the Endurance V8, a seven - speed transmission was
introduced to improve fuel economy, acceleration and torque, along with an increase in horsepower from 317 to 390 hp at 5,200 rpm. The exterior moderately
differs from the updated Patrol, that was introduced in early 2014. As with the previous generation, the Armada continued to offer 2WD and 4WD and available in
SV, SL, and Platinum trims.
</item 6>

<item 7>
Toyota
By the early 1960s, the US had begun placing stiff import tariffs on certain vehicles. The so - called ``chicken tax ''of 1964 placed a 25% tax on imported
light trucks. In response to the tariff, Toyota, Nissan Motor Co. and Honda Motor Co. began building plants in the US by the early 1980s.
</item 7>

<item 8>
Acura MDX
The Acura MDX, or Honda MDX as known in Japan and Australia (only the first generation was imported), is a mid-size three-row luxury crossover, produced by the
Japanese automaker Honda under its Acura luxury nameplate since 2000. The alphanumeric moniker stands for "Multi-Dimensional luxury". According to Honda, the
MDX is the best-selling three-row luxury crossover of all time, with cumulative U.S. sales expected to surpass 700,000 units before the end of 2014. It has
ranked as the second-best selling luxury crossover after the Lexus RX, which offers only two rows of seats.
</item 8>

<item 9>
Roush Fenway Racing
Roush Fenway Racing, originally Roush Racing, is an American professional stock car racing team that currently competes in the Monster Energy NASCAR Cup Series,
and the Xfinity Series. Once one of NASCAR's largest premier racing teams, Roush runs teams in the Monster Energy Cup Series, Xfinity Series, and formerly in
the Camping World Truck Series and ARCA Racing Series. In the NASCAR Cup Series, the team fields the No. 6 Ford Fusion full - time for Trevor Bayne, and the No.
17 Fusion full - time for Ricky Stenhouse Jr. In the Xfinity Series, the team currently fields the No. 16 Ford Mustang full - time for Ryan Reed, and the No. 60
Mustang part - time for Ty Majeski
</item 9>

<item 10>
EMD E6
The EMD E6 was a , A1A-A1A, passenger train locomotive manufactured by Electro-Motive Corporation, and its corporate successor, General Motors Electro-Motive
Division, of La Grange, Illinois. The cab version, E6A, was manufactured from November 1939 to September 1942; 91 were produced. The booster version, E6B, was
manufactured from April 1940 to February 1942; 26 were produced. The was achieved by putting two , 12-cylinder, model 567 engines in the engine compartment.
Each engine drove its own electrical generator to power the traction motors. The E6 was the seventh model in a long line of passenger diesels of similar design
known as EMD E-units.
</item 10>

<item 11>
RX J1856.5−3754
RX J1856.5−3754 (also called RX J185635−3754, RX J185635−375, and various other designations) is a nearby neutron star in the constellation Corona Australis.
</item 11>

<item 12>
Ford Motor Company Edgewater Assembly Plant
The Ford Motor Company Edgewater Assembly Plant was located in Edgewater, Bergen County, New Jersey, United States. The factory began operations in 1930 and was
closed in 1955, having been replaced by the Mahwah Assembly plant. The building was built in 1929 and added to the National Register of Historic Places on
September 15, 1983, located at 309 River Road. The building was torn down in 2006 and replaced with a residential development.
</item 12>

<item 13>
Jaguar E-Pace
The Jaguar E-Pace is a subcompact luxury crossover SUV produced by the British car manufacturer Jaguar Land Rover (JLR). It was officially revealed on 13 July
2017.
</item 13>

<item 14>
BTR-4
The BTR-4 "Bucephalus" (BTR; / Bronetransporter, literally Armoured Transporter) is an amphibious 8x8 wheeled armoured personnel carrier (APC) designed in
Ukraine by the Kharkiv Morozov Machine Building Design Bureau (SOE KMDB) as a private venture. The prototype, which was designed as a private venture, was
unveiled at the Aviasvit 2006 exhibition held in Ukraine in June 2006. It is currently operated by Iraq, Kazakhstan, Nigeria, and Ukraine, with up to 500
vehicles produced for all operators. It is availible in multiple different configurations, including but not limited to an ambulance, armoured recovery vehicle,
and infantry support version. They have seen action in both the War in Donbass, and the capture of Jurf Al Nasr from ISIL.
</item 14>

<item 15>
Ferrari 575M Maranello
The Ferrari 575M Maranello (Type F133) is a two-seat, two-door, grand tourer manufactured by Italian automobile manufacturer Ferrari. Launched in 2002, it is
essentially an updated 550 Maranello featuring minor styling changes from Pininfarina. The 575M was replaced by the 599 GTB in the first half of 2006.
</item 15>

<item 16>
Daihatsu Boon
The is a subcompact car produced by Japanese automaker Daihatsu since 2004, and also sold as the . The Passo is sold at "Toyota Corolla Store" Japanese
dealerships.
</item 16>

<item 17>
T-40
The last batch of T-40s were produced with BM-8-24 Katyusha rocket racks mounted instead of a turret. This version provided a mobile mount for a 24-rail
multiple-launch rocket system, firing 82 mm unguided rockets. A total of 44 T-40s were converted into this model in autumn 1941.
</item 17>

<item 18>
Genesis Motor
Genesis Motors is the luxury vehicle division of the South Korean vehicle manufacturer Hyundai Motor Group. Initially envisioned along with the plan for
Hyundai's new luxury sedan Hyundai Genesis in 2004, the Genesis brand was officially announced as a standalone marque on 4 November 2015.
</item 18>

<item 19>
Datsun
Datsun (, ) is an automobile brand owned by Nissan. Datsun's original production run began in 1931. From 1958 to 1986, only vehicles exported by Nissan were
identified as Datsun. By 1986 Nissan had phased out the Datsun name, but re-launched it in June 2013 as the brand for low-cost vehicles manufactured for
emerging markets.
</item 19>

<item 20>
BMW 1 Series
The first generation was produced in hatchback, coupe and convertible body styles. Since the second generation (introduced in 2013), the coupé and convertible
models have been marketed as the 2 Series, therefore the 1 Series range no longer includes these body styles. A sedan model became available for the Chinese
market in 2017.
</item 20>

<item 21>
Mercedes-Benz T2
The Mercedes-Benz T2 was a transporter manufactured by Daimler-Benz. The T2 is also known as the "Düsseldorf transporter", since it was built in Düsseldorf from
1967 on. The third series, built from 1996 at Ludwigsfelde, was branded the Mercedes-Benz Vario. Some T2s were assembled by Mercedes-Benz España in their
Alcobendas assembly plant.
</item 21>

<item 22>
Nissan Rogue
The Nissan Rogue is a compact crossover SUV produced by the Japanese automaker Nissan. It made its debut in October 2007 for the 2008 model year. The current
model, the second generation launched in 2013, is the North American version of the Nissan X-Trail. It is currently Nissan's best - selling vehicle in the
United States.
</item 22>

<item 23>
Datsun 1500, 1600, 2000 Roadster
The Datsun 1500/1600/2000 Roadster, also known as the Datsun Fairlady in certain markets, is a sports car produced by Datsun in Japan from 1961 to 1970. It made
its debut at the Tokyo Motor show in 1961, several months before the roll-out of the MGB.
</item 23>

<item 24>
Mercedes-Benz G-Class
The Mercedes - Benz G - Class, sometimes called G - Wagen (short for Geländewagen, ``cross country vehicle ''), is a mid-size four - wheel drive luxury SUV
manufactured by Magna Steyr (formerly Steyr - Daimler - Puch) in Austria and sold by Mercedes - Benz. In certain markets, it has been sold under the Puch name
as Puch G. The G - wagen is characterized by its boxy styling and body - on - frame construction. It uses three fully locking differentials, one of the few
vehicles to have such a feature. Despite the introduction of an intended replacement, the unibody SUV Mercedes - Benz GL - Class in 2006, the G - Class is still
in production and is one of the longest produced Mercedes - Benz in Daimler's history, with a span of 35 years. Only the Unimog surpasses it.
</item 24>

<item 25>
Acura Legend
The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand,
Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the
Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the
North American version of the KA9 series Honda Legend.
</item 25>

<item 26>
Crosley-class high speed transport
"Crosley"-class high speed transports were high speed transport ships that served in the United States Navy during World War II. Some stayed in commission long
enough to serve in the Korean War and the Vietnam War. All of them were converted from s during construction except for , which was converted a year after her
construction. After World War II ended, several of the ships were sold to Mexico, South Korea, Taiwan, and Colombia.
</item 26>

<item 27>
Yamaha Royal Star Venture
The Yamaha Royal Star Venture is a luxury touring motorcycle built by the Yamaha Motor Company. It is a premier touring motorcycle manufactured in two forms by
Yamaha from 1983 to 1993 and from 1999 to 2013.
</item 27>

<item 28>
Grand Theft Auto V
A re-release of the game was announced for Microsoft Windows (PC), PlayStation 4 and Xbox One at E3 2014. This enhanced version features an increased draw
distance, finer texture details, denser traffic, upgraded weather effects, and new wildlife and vegetation. It includes a new on-foot first-person view option,
which required the development team to overhaul the animation system to accommodate first-person gameplay. The PlayStation 4 and Xbox One versions were released
on 18 November 2014. The PC version, initially scheduled for simultaneous release with the console versions, was delayed until 14 April 2015. According to
Rockstar, it required extra development time for "polish". The PC version is capable of 60 frames per second gameplay at 4K resolution, and the Rockstar Editor
lets players capture and edit gameplay videos. Plans to develop single-player downloadable content were later scrapped as the team focused resources on Grand
Theft Auto Online and Red Dead Redemption 2.
</item 28>

<item 29>
Automeccanica
Automeccanica was a Greek automobile producing company. Founded in 1979, it was one of the companies that produced the "passenger-utility" type of vehicle
popular in Greece at the time for tax categorization reasons. Its creators were former executives of "Autokinitoviomihania Ellados" (meaning 'Greek Car
Industry') a company founded in 1975 to also produce vehicles of this type – it assembled Italian Fissore models based on Fiat products, as well as other Fiat
models and variants. Automeccanica followed a different path, building the "Zebra" model, a passenger-utility car based on the "Daihatsu Charade", as well as
assembling the "Charade" itself. In 1985, when the law favoring the "Zebra"-type vehicles changed, Automeccanica stopped its production (after about 2,000 units
had been built) and started licence production of the Soviet Lada Niva model, while it developed its own cabrio-version of the car.
</item 29>

<item 30>
Automotive industry
Rank Group Country Vehicles Toyota Japan 10,213,486 Volkswagen Group Germany 10,126,281 Hyundai South Korea 7,889,538 General Motors United States 7,793,066 5
Ford United States 6,429,485 6 Nissan Japan 5,556,241 7 Honda Japan 4,999,266 8 Fiat Chrysler Automobiles Italy / United States 4,681,457 9 Renault France
3,373,278 10 PSA France 3,152,787 11 Suzuki Japan 2,945,295 12 SAIC China 2,566,793 13 Daimler Germany 2,526,450 14 BMW Germany 2,359,756 15 Changan China
1,715,871
</item 30>

<item 31>
Ford Corsair
The name Ford Corsair was used both for a car produced by Ford of Britain between 1963 and 1970 and for an unrelated Nissan based automobile marketed by Ford
Australia between 1989 and 1992.
</item 31>

<item 32>
Xbox 360
Noire. In addition, Xbox 360 versions of cross-platform games were generally considered superior to their PS3 counterparts in 2006 and 2007, due in part to the
difficulties of programming for the PS3.
</item 32>

<item 33>
Hino Dutro
The Hino Dutro () is a light commercial truck shared with the Toyota Dyna, manufactured by Hino Motors. Like the Dyna and its twin Toyoace, the Dutro is built
on the U300 platform for standard cab, or U400 platform for the wide cab and offered in many different chassis type suitable for different purposes. The Dutro
took over from the earlier Ranger 2 (and Ranger 3), a badge-engineered version of Daihatsu's Delta series. Outside of Japan, it is also known as the '300
series'.
</item 33>

<item 34>
Hyundai Global 900
The Hyundai Global 900 (hangul:현대 글로벌900) is a heavy-duty bus built by Hyundai Motor Company. It was primarily available as short-body city bus and tourist
buses.
</item 34>

<item 35>
Hirox
Hirox (ハイロックス) is a lens company in Tokyo, Japan that created the first digital microscope in 1985. This company is now known as Hirox Co Ltd. Hirox's main
industry is digital microscopes, but still makes the lenses for a variety of items including rangefinders.
</item 35>

<item 36>
Infiniti Kuraza
The Infiniti Kuraza is a concept car designed by Nissan, under the Infiniti brand at the Nissan Technical Center in Atsugi, Japan, headed by product design
director Kojii Nagano. It made its world debut in Detroit, at the 2005 North American International Auto Show. The Infiniti Kuraza ultimately never made it to
production.
</item 36>

<item 37>
Chevrolet Opala
The Chevrolet Opala was a Brazilian executive car sold under the Chevrolet brand in South America from 1969 to 1992, by General Motors do Brasil. It was derived
from the German Opel Rekord Series C, Opel Commodore Series A, but used USA-sourced engines and a local design styling. Two four-cylinder engines: the Chevrolet
153ci 4-cylinder from Chevy II/Nova, which later got a new crankshaft stroke and cylinder bore, changing its size to 151ci (usually mistaken for the Pontiac
Iron Duke engine), and the six-cylinder 250 from the contemporary line of North American car/light truck production. GM manufactured about one million units
including the Opala sedan, Opala Coupé, and the station wagon variant, the Opala Caravan. It was replaced by the Chevrolet Omega in 1992, also an Opel spinoff.
It was the first passenger car built by GM in Brazil by the General Motors do Brasil division. A luxury version of the Opala was marketed as the Chevrolet
Diplomata.
</item 37>

<item 38>
Toyota
From September 1947, Toyota's small - sized vehicles were sold under the name ``Toyopet ''(トヨペット). The first vehicle sold under this name was the Toyopet SA,
but it also included vehicles such as the Toyopet SB light truck, Toyopet Stout light truck, Toyopet Crown, Toyopet Master, and the Toyopet Corona. The word``
Toyopet (Japanese article)'' was a nickname given to the Toyota SA due to its small size, as the result of a naming contest the Toyota Company organized in
1947. However, when Toyota eventually entered the American market in 1957 with the Crown, the name was not well received due to connotations of toys and pets.
The name was soon dropped for the American market, but continued in other markets until the mid-1960s.
</item 38>

<item 39>
Bristol Commercial Vehicles
Bristol Commercial Vehicles was a vehicle manufacturer located in Bristol, England. Most production was of buses but trucks and railbus chassis were also built.
</item 39>

<item 40>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 40>

<item 41>
Yaxing Coach
Yaxing Coach (Yangzhou Yaxing Motor Coach Co., Ltd) is a bus manufacturer based in Yangzhou, Jiangsu, China. It is a subsidiary of Jiangsu Yaxing that was
founded in 1998. Buses are produced under the "Yaxing", "Yangtse（Yangzlv）", and more recently Asiastar brands.
</item 41>

<item 42>
Acura EL
The Acura EL is a subcompact executive car that was built at Honda's Alliston, Ontario, plant, and also the first Acura built in Canada. The EL is a
badge-engineered Honda Civic with a higher level of features.
</item 42>

<item 43>
Nissan Actic
The Nissan Actic was a concept car design study by Nissan Design America in La Jolla, California, and presented at the 2004 North American International Auto
Show. The vehicle itself is a crossover SUV style, with smooth, bullet-shaped bodywork that looks vaguely like a small Nissan Murano.
</item 43>

<item 44>
Russell Motor Car Company
The Russell Motor Car Company was an automobile manufacturer in Toronto, Canada, that produced cars from 1904 to 1916. The company is considered to have
produced Canada's first successful automobile.
</item 44>

<item 45>
Lincoln Town Car
Lincoln Town Car Overview Manufacturer The Lincoln Motor Company (Ford Motor Company) Production 1980 -- 2011 Model years 1981 -- 2011 Body and chassis Class
Full - size luxury car (F) Layout FR layout Platform Ford Panther platform Related Mercury Grand Marquis Ford Crown Victoria Chronology Predecessor Lincoln
Continental (1980) Successor Lincoln MKS (full - size sedan) Lincoln Continental (2017)
</item 45>

<item 46>
Scion xD
The Scion xD is a five-door subcompact hatchback marketed in the U.S. and Canada by Japanese manufacturer Toyota beginning with the 2008 model year — replacing
the xA. The Scion xD and the second generation xB were first shown to the public on February 8, 2007 at the Chicago Auto Show. The xD appeared in Scion
showrooms in mid-2007 in the USA and in 2011 for Canada. The Scion xD was discontinued in 2014, and was succeeded by the Toyota C-HR in 2017.
</item 46>

<item 47>
Automeccanica
In 1988 it acquired its former "father" company, "Autokinitoviomihania Ellados" and the latter's factory in Thiva. Automeccanica went out of the
car-construction business in 1995.
</item 47>

<item 48>
Acura ZDX
The Acura ZDX is a mid-size luxury crossover SUV developed by Honda for its upmarket brand Acura. The car was originally scheduled to be called the Acura MSX.
The ZDX debuted at the 2009 New York International Auto Show on April 8, 2009. The vehicle was also the first to be completely designed at Acura's southern
California design studio in Torrance.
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
Acura RDX
Second generation Acura RDX 2013 Acura RDX Overview Production Mar 2012 -- present Model years 2013 -- present Assembly East Liberty, Ohio, United States East
Liberty Auto Plant Powertrain Engine 3.0 L J30Y1 V6 (China Only) 3.5 L J35Y V6 Transmission 6 - speed automatic Dimensions Wheelbase 105.7 inches (9 foot 6
inches Length 183.7 inches (16 ft 7 inches Width 73 inches (6 foot 7 inches) Height 64.2 inches (5 foot 8 inches Curb weight 3,717 lb (1,686 kg) (FWD) 3,838 lb
(1,741 kg) (AWD)
</item 51>

<item 52>
Nissan Fuga
The Nissan Fuga (Japanese: 日産・フーガ "Nissan Fūga") is a mid-size luxury sedan produced by Japanese automaker Nissan since October 2004. It is built on a wider,
stretched wheelbase version of the Nissan FM platform. After the Nissan Cima and Nissan President were discontinued in August 2010, the Fuga became Nissan's
flagship vehicle. In North America and Europe, the Fuga is sold as the second and third-generation Infiniti M (Q70 from 2014), where it has been the flagship of
the Infiniti luxury division of Nissan since 2006.
</item 52>

<item 53>
Chevrolet Astro
Chevrolet Astro / GMC Safari Overview Manufacturer General Motors Also called GMC Safari Production 1985 -- 2005 Assembly Baltimore Assembly, Baltimore,
Maryland Body and chassis Class Van Body style 3 - door cargo van 3 - door passenger van Layout Front engine, Rear - wheel drive / All - wheel drive Powertrain
Transmission 4 - speed Automatic 4 - speed Manual 5 - speed manual Chronology Successor Chevrolet Uplander (Astro, passenger van) Chevrolet Traverse (Astro,
passenger van) GMC Acadia (Safari, passenger van) Chevrolet City Express (Astro and Safari, cargo van) Chevrolet Express (Astro and Safari, both cargo and
passenger)
</item 53>

<item 54>
Brunswick Boat Group
The Brunswick Boat Group, headquartered in Knoxville, Tennessee, United States, is the largest maker of pleasure boats in the world. The company's net sales
were US$1.7 billion in 2008, and US$1.0 billion in 2012. The Boat Group makes Sea Ray, Bayliner and Meridian pleasure boats; Boston Whaler offshore fishing
boats; and Crestliner, Cypress Cay, Harris (formerly FloteBote), Lowe, Lund, Princecraft fishing, deck and pontoon boats. Brunswick is one of the largest boat
makers by units in Europe, with Quicksilver, Uttern and Valiant boat brands. In New Zealand, Brunswick also owns the Rayglass boat brand. Brunswick markets its
specialty boats through Brunswick Commercial and Government Products. Attwood and Kellogg boat parts and accessories, once a part of the group, are now a part
of the Mercury Marine group.
</item 54>

<item 55>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 55>

<item 56>
Datsun DC-3
The Datsun DC-3 was a lightweight automobile produced by Nissan and sold under the Datsun brand in 1952. The series was a predecessor to the Fairlady sports
cars, and succeeded the pre-war Road Star. It was powered by the 860 cc Nissan D10 straight-four engine which produced and could propel the DC-3 to . The side
badges read "Datsun 20" ("20" meaning 20PS). Leaf springs were used in the suspension, and a three-speed manual transmission was specified. Four people could
ride in the DC-3. Only 50 DC-3s were ever built; of these, 30 were sold (the remaining cars were converted back into trucks). A variant of the DC-3 was the
Datsun 5147 pickup.
</item 56>

<item 57>
Louis Delâge
Born Pierre Louis Delâge to a family of modest means in Cognac in the Charente "département" of France, as an infant he lost the sight in one eye. At the age of
sixteen, he went to study at a trade school Arts et Métiers ParisTech in the city of Angers, graduating with an engineering degree in 1893. Delage then
fulfilled his military obligation and was stationed in Algeria. Discharged in 1895, he found work with a railway company in the south of France but in 1900
moved to Paris. There, he was employed in the engineering and design department of a motor vehicle manufacturing concern until 1903 when he received an offer to
join the fledgling Renault automobile company.
</item 57>

<item 58>
Mohamed Atta's Nissan
]A 2001 Nissan Altima, 1N4DL01D81C212547 is the VIN of a blue rental car belonging to Alamo Rent a Car, that was found in the Portland International Jetport
parking lot, following the September 11, 2001 attacks. It was issued a Massachusetts license plate 3335 VI.
</item 58>

<item 59>
BMW
BMW cars have been officially sold in the United States since 1956 and manufactured in the United States since 1994. The first BMW dealership in the United
States opened in 1975. In 2016, BMW was the twelfth highest selling brand in the United States.
</item 59>

<item 60>
Infiniti Q45
The Infiniti Q45 is a full-size luxury car which was sold by Nissan's Infiniti brand from 1989 until 2006. It is a rear wheel drive, four-door sedan powered by
a V8 engine. Early generations were based on the automaker's Japanese-market flagship sedan, the Nissan President, while models produced after 1996 were based
on the slightly smaller Nissan Cima. Exports of the Q45 ceased after 2006, but the Cima continued to be sold in Japan until August 2010, when production of both
the Cima and President ended.
</item 60>

<item 61>
Pierce Manufacturing
Pierce Manufacturing is an American, Appleton, Wisconsin-based manufacturer of custom fire and rescue apparatus and a wholly owned subsidiary of Oshkosh
Corporation. Pierce was acquired by Oshkosh in 1996 and is currently the largest fire apparatus company in the world. The company was founded in 1913 by
Humphrey Pierce and his son Dudley as the Pierce Auto Body Works Inc., and concentrated on building custom truck bodies for the Ford Model T. The first
production facility was designed in 1917 and enlarged in 1918 by architect Wallace W. DeLong. From the 1960s to the early 1980s, Pierce was primarily known for
building custom bodies on commercial and other manufacturer's custom chassis, and was considered an original equipment manufacturer (OEM).
</item 61>

<item 62>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Manchester, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 62>

<item 63>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
</item 63>

<item 64>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Farnham, Surrey, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 64>

<item 65>
Scion bbX
The Scion bbX was first concept car to be revealed by Toyota for its daughter company, Scion. The concept was first shown at the New York International Auto
Show in 2003. As shown at the motor show, the bbX is very similar to the design of the Scion xB, sold for two generations from 2003 to 2015.
</item 65>

<item 66>
Rolls-Royce Cullinan
Series production of the Cullinan is expected to begin in the second half of 2018, while first customer deliveries will take place in the first quarter of 2019.
</item 66>

<item 67>
1973 oil crisis
The crisis reduced the demand for large cars. Japanese imports, primarily the Toyota Corona, the Toyota Corolla, the Datsun B210, the Datsun 510, the Honda
Civic, the Mitsubishi Galant (a captive import from Chrysler sold as the Dodge Colt), the Subaru DL, and later the Honda Accord all had four cylinder engines
that were more fuel efficient than the typical American V8 and six cylinder engines. Japanese imports became mass-market leaders with unibody construction and
front-wheel drive, which became de facto standards.
</item 67>

<item 68>
Datsun Type 12
The 1933 Datsun Type 12 was a small car produced by the Nissan corporation. The name Datsun was used by DAT for their line of small cars. After the DAT
corporation was absorbed into Nissan, these cars continued to be produced, and the original model name was maintained. The Type 12 was basically similar to the
earlier 1932 Type 11, but had a larger engine.
</item 68>

<item 69>
Toyopet Master
The Toyopet Master, introduced in January 1955, is a passenger car that was an update to the SF/RH model with a modernized body. As for its predecessor, it has
a ladder frame with leaf sprung front and rear axles. The Toyopet Master was an evolution of an earlier Toyota sedan called the Toyota SF/RH model (also known
as the Super), and was sold in parallel with the first Toyota Crown. The more conservative Master was introduced as a frugally equipped version meant for taxi
usage. The Master and Crown shared the same R-series engine, which produces in the Master. It was sold at a chain of Toyota Japan dealerships called "Toyota
Store", next to the more upscale Crown, which was intended as a private purchase alternative to the Master.
</item 69>

<item 70>
Duesenberg Model J
The Duesenberg Model J is a luxury automobile made by Duesenberg. Intended to compete with the most luxurious and powerful cars in the world, it was introduced
in 1928, the year before the stock market crash that led to the Great Depression. The Model J, available with a supercharger after 1932, was sold until 1937.
</item 70>

<item 71>
Pontiac Firebird
Pontiac Firebird Trans Am Overview Manufacturer General Motors Production 1969 -- 2002 Body and chassis Class Pony car, Muscle car Body style 2 - door
convertible 1969, 1987 -- 1989 Pontiac sanctioned special edition, 1991 -- 1992, 1994 -- 2002 2 - door coupe 1969 -- 2002 Layout FR layout Platform F - body
</item 71>

<item 72>
Scion (automobile)
Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion
brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed
trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their
vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the
United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into
Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
</item 72>

<item 73>
Daihatsu Charmant
The Daihatsu Charmant is a subcompact sedan built by Daihatsu of Japan, based on the Toyota Corolla. It was replaced by the Daihatsu Applause. The Charmant was
originally a spin-off of the Toyota Corolla of the 1970s; model changes paralleled those of the Corolla. All Charmants were fitted with Toyota inline-four
engines, ranging from 1.2 to 1.6 litres. The word "charmant" is French for charming.
</item 73>

<item 74>
TorqueFlite
TorqueFlite (also seen as Torqueflite) is the trademarked name of Chrysler Corporation's automatic transmissions, starting with the three-speed unit introduced
late in the 1956 model year as a successor to Chrysler's two-speed PowerFlite. In the 1990s, the TorqueFlite name was dropped in favor of alphanumeric
designations, although the latest ZF-based transmissions with the 8-speed automatic has revived the name.
</item 74>

<item 75>
Nissan Rogue
Nissan Rogue 2014 S AWD Overview Production 2013 -- present Assembly Smyrna, Tennessee, United States (Nissan USA) Designer Keisuke Otsuki Body and chassis
Platform Nissan CMF platform (CMF - CD) Related Nissan Rogue Nissan Qashqai Renault Koleos Powertrain Engine Petrol 2.0 L MR20DD 143 hp (106 kW) I4 (144 hp for
X-Trail Hybrid) 2.5 L QR25DE 170 hp (126 kW) I4 Diesel 2.0 L 177 bhp (130kW) I4) 1.6 L Y9M 130 bhp (96 kW) I4 Transmission 6 - speed manual 6 - speed automatic
CVT Dimensions Wheelbase 2,705 mm (106.5 in) Length 4,641 mm (182.7 in) Width 1,820 mm (71.65 in) Height 1,709 mm (67.3 in) Chronology Predecessor Nissan
Qashqai + 2 (7 passenger models only)
</item 75>

<item 76>
Commer
Commer was a British manufacturer of commercial vehicles from 1905 until 1979. Commer vehicles included car-derived vans, light vans, medium to heavy commercial
trucks, military vehicles and buses. The company also designed and built some of its own diesel engines for its heavy commercial vehicles.
</item 76>

<item 77>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 77>

<item 78>
HPD ARX-03
The HPD ARX-03a, ARX-03b, and ARX-03c are Le Mans Prototypes race cars developed by Honda Performance Development in 2012. The 03a model utilizes a Honda V8
engine for use in the LMP1 category, while the 03b uses a turbocharged V6 engine for the LMP2 category. Three teams have already announced their use of the
ARX-03 in the FIA World Endurance Championship and the American Le Mans Series, as well as at the 24 Hours of Le Mans. Muscle Milk Pickett Racing have purchased
an 03a for use in the American Le Mans Series, joined by two 03bs for Level 5 Motorsports. In the FIA World Endurance Championship, Strakka Racing and JRM
Racing will campaign a single 03a each, joined by a single-car 03b entry by Starworks Motorsport in LMP2.
</item 78>

<item 79>
Hyundai Trago
The Hyundai Trago (hangul:현대 트라고) is a line of heavy-duty commercial vehicle by Hyundai Motor Company in luxury commercial vehicle. The range was primarily
available as luxury cargo and dump truck, tractor. Its model truck name is 'Hyundai', but in USA and Canada it was known as Bering HD or Bering HDMX, and Korea
truck based it was known as Hyundai New Power Truck.
</item 79>

<item 80>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 80>

<item 81>
List of best-selling automobiles
While references to verify the manufacturers' claims have been included, there is always the possibility of inaccuracy or hyperbole. Also note that a single
vehicle can be sold concurrently under several nameplates in different markets, as with for example the Nissan Sunny; in such circumstances manufacturers often
provide only cumulative units sold figures for all models. As a result, there is no definitive standard for measuring units sold; Volkswagen has claimed its
Beetle as the bestselling car in history as it did not substantially change throughout its production run. By contrast, Toyota has applied the Corolla nameplate
to 11 generations since 1966, which have sold over 40 million through July 2013.
</item 81>

<item 82>
Bristol 406
The Bristol 406 was a luxury car produced between 1958 and 1961 by British manufacturer Bristol Aeroplane Co. Their cars were constructed to very high
engineering standards and were intended to be long-lasting to justify their very high price. Buyers might arrange considerable changes to the specification of
their own particular vehicle. Bristol Aeroplane's car division later became Bristol Cars.
</item 82>

<item 83>
Intrall
Intrall, or International Truck Alliance, is a Russo-British automotive company with headquarters in London, England, and manufacturing in Poland. At the end of
2003, the company acquired from Intrall Treasury factory of Daewoo Motor Poland in Lublin, then operating from January 2004 to 2007 years, called Intrall
Poland. Under the new production in 2005, FSC Lublin and Honker models were produced under the "Intrall" brand. In 2006 the company acquired the rights to
produce models of trucks of the Czech brand Praga. A brand-new commercial van/truck was developed called the "Intrall Lubo".
</item 83>

<item 84>
Toyopet Master
The Toyopet Master range also included the Masterline RR16 pickup, the Masterline RR17 van and the Masterline RR19 double pickup (with two rows of seats). They
were introduced in November 1955, originally only as a single-cab pickup and a van. The double pickup was added in August 1956, around which time the engine was
upgraded to provide . These replaced the SG commercial models and were the first car-based trucks to enter production in Japan. The Masterline commercial models
were carried over after the discontinuation of the Master. They were built until replaced by a new Crown-based Masterline in March 1959, for the Toyota Store
sales channel. A smaller Coronaline version was also developed to be sold through Toyopet dealers.
</item 84>

<item 85>
AMC Gremlin
The AMC Gremlin (also American Motors Gremlin) is an American subcompact automobile introduced in 1970, manufactured and marketed in a single, two-door body
style in America (1970-1978) by American Motors Corporation (AMC) — as well as in Mexico (1974-1978) by AMC's Vehículos Automotores Mexicanos (VAM) subsidiary.
</item 85>

<item 86>
Bristol 403
The Bristol 403 is a luxury car which was produced from 1953 to 1955 by British manufacturer Bristol Aeroplane Co. (whose car division later became Bristol
Cars). The 403 was the third of the eventual five series of Bristols powered by the BMW-derived pushrod straight-six engine. It replaced the Bristol 401 and 402
in 1953 and continued in production for two years.
</item 86>

<item 87>
IPod
BMW released the first iPod automobile interface, allowing drivers of newer BMW vehicles to control an iPod using either the built-in steering wheel controls or
the radio head-unit buttons. Apple announced in 2005 that similar systems would be available for other vehicle brands, including Mercedes-Benz, Volvo, Nissan,
Toyota, Alfa Romeo, Ferrari, Acura, Audi, Honda, Renault, Infiniti and Volkswagen. Scion offers standard iPod connectivity on all their cars.
</item 87>

<item 88>
Scion xB
The Scion xB is a compact car (subcompact car in its first generation) made by Toyota for the United States market and sold under their youth-oriented Scion
brand. It is a box-shaped, 5-door hatchback.
</item 88>

<item 89>
Formula One car
The combination of light weight (642 kg in race trim for 2013), power (900 bhp with the 3.0 L V10, 780 bhp (582 kW) with the 2007 regulation 2.4 L V8, 950 + bhp
with 2016 1.6 L V6 turbo), aerodynamics, and ultra-high - performance tyres is what gives the F1 car its high performance figures. The principal consideration
for F1 designers is acceleration, and not simply top speed. Three types of acceleration can be considered to assess a car's performance:
</item 89>

<item 90>
Mercedes-Benz G-Class
The Mercedes - Benz G - Class, sometimes called G - Wagen (short for Geländewagen, ``cross country vehicle ''), is a mid-size four - wheel drive luxury SUV
manufactured by Magna Steyr (formerly Steyr - Daimler - Puch) in Austria and sold by Mercedes - Benz. In certain markets, it has been sold under the Puch name
as Puch G. The G - wagen is characterised by its boxy styling and body - on - frame construction. It uses three fully locking differentials, one of the few
vehicles to have such a feature. Despite the introduction of an intended replacement, the unibody SUV Mercedes - Benz GL - Class in 2006, the G - Class is still
in production and is one of the longest produced Mercedes - Benz in Daimler's history, with a span of 35 years. Only the Unimog surpasses it.
</item 90>

<item 91>
General Motors EN-V
Designed for urban environments and around an extrapolation of the P.U.M.A. prototype announced by GM and Segway in 2009, the EN-V was unveiled at the joint GM
& SAIC pavilion at the Expo 2010 in Shanghai from 1 May through 31 October 2010. Three different vehicles are showcased, 笑 "Xiao" (Laugh), 骄 "Jiao" (Pride) and
妙 "Miao" (Magic).
</item 91>

<item 92>
Kawasaki MULE
Kawasaki MULE Kawasaki MULE 3010 Diesel Overview Manufacturer Kawasaki Heavy Industries Motorcycle & Engine Production 1988 -- present Body and chassis Class
UTV Body style Open cab utility vehicle
</item 92>

<item 93>
Hyundai Aero City
The Hyundai Aero City (hangul:현대 에어로시티) is a heavy-duty single-decker bus built by Hyundai Motor Company and primarily used as a city bus and a intercity bus as
either a complete bus or a bus chassis. It is distinguishable by a front 'Aero City' badge, but the common Hyundai badge is usually on the rear. The model's
principal competitors is the Daewoo BS/BM bus series, but it also competed against the now-discontinued Kia AM bus series (originally Asia AM).
</item 93>

<item 94>
National Car Test
The National Car Test (the NCT) was introduced in 2000, since when all cars four years and older must undergo an NCT. The NCT due date is calculated by
reference to the date of first registration of the car, with tests due every two years for cars younger than 10 years. Annual Testing was introduced in June
2011 and is now a legal requirement for vehicles that present for their 10th anniversary test and each subsequent test. Vehicles can be inspected up to 90 days
in advance of the anniversary of the registration date. The waiting lists have proven to be long, with the 'priority list' taking in excess of a month.
</item 94>

<item 95>
Chevrolet Malibu
The Chevrolet Malibu is a mid-size car manufactured and marketed by Chevrolet from 1964 to 1983 and since 1997. The Malibu began as a trim - level of the
Chevrolet Chevelle, becoming its own model line in 1978. Originally a rear - wheel - drive intermediate, GM revived the Malibu nameplate as a front - wheel -
drive car in 1997.
</item 95>

<item 96>
Hyundai Universe
The Hyundai Universe (hangul:현대 유니버스) is a heavy-duty luxury coach built by Hyundai Motor Company. It is primarily available as luxury hi-classic tourist buses.
</item 96>

<item 97>
Adidas Yeezy
The Yeezy Boost 350 V2 ``Beluga ''was revealed at the Yeezy Season 3 show and was released on September 24, 2016. It is considered a remake of the previous
Yeezy Boost 350 and features several outer changes, such as a different pattern, removed heel tab, and a large stripe running around the outer side of the shoe
with the characters`` SPLY - 350''. The sole also has been updated to be transparent and features full - length visibility of the boost material midsole through
a grid - pattern opening on the outsole. September 24, 2016, was the release date of the Yeezy Boost V2 ``Beluga ''. It featured an all Grey outsole and
primeknit, with a large colored orange stripe with the words`` SPLY - 350''. On November 23, 2016, three new colorways released, ``Copper '',`` Green'', and
``Red '', featuring an all black outsole and primeknit, with a large colored stripe with the words`` SPLY - 350''.
</item 97>

<item 98>
Delage
Delage was a French luxury automobile and racecar company founded in 1905 by Louis Delage in Levallois-Perret near Paris; it was acquired by Delahaye in 1935
and ceased operation in 1953.
</item 98>

<item 99>
Lion (automobile)
The Lion was an automobile built in Adrian, Michigan, United States, by the Lion Motor Car Company from 1909-12. The Lion had a four-cylinder 40 hp engine, and
was available in at least three body types. The 1912 model cost $1,600 and came equipped with internal expanding brakes with drums of diameter. A fire in 1912
destroyed 150 cars in the factory, and the company never recovered and closed. Only two examples remain; one in a museum in Adrian, Michigan and another in
Australia.
</item 99>

<item 100>
USS Rhodes (DE-384)
USS "Rhodes" (DE-384) was an "Edsall"-class destroyer escort built for the United States Navy during World War II. She served in the Atlantic Ocean and the
Pacific Ocean and provided destroyer escort protection against submarine and air attack for Navy vessels and convoys. Post-war she served the Navy as a radar
picket ship.
</item 100>
=== END ITEM id=240392b3121e2742 ===

=== ITEM id=bbaaaae6fabdeda8 ===
Gold sentences and facts:
Sentence 0: Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix. It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
  Fact 0.0: Tucson is located 118 mi (190 km) southeast of Phoenix.
  Fact 0.1: Tucson is located 60 mi (97 km) north of the United States-Mexico border.
  Fact 0.2: The 2010 United States Census put Tucson's population at 520,116.
  Fact 0.3: The 2010 United States Census put Tucson's metropolitan area population at 980,263.
  Fact 0.4: In 2009, Tucson ranked as the 32nd largest city in the United States.
  Fact 0.5: In 2009, Tucson ranked as the 52nd largest metropolitan area in the United States.
  Fact 0.6: Tucson is a major city in the Arizona Sun Corridor.
  Fact 0.7: Tucson is the largest city in southern Arizona.
  Fact 0.8: Tucson is the second largest city in Arizona, after Phoenix.
  Fact 0.9: Tucson is the largest city in the area of the Gadsden Purchase.
  Fact 0.10: As of 2015, the Greater Tucson Metro area has exceeded a population of 1 million.
Sentence 1: By 1900, 7,531 people lived in the city. The population increased gradually to 13,913 in 1910. At about this time, the U.S. Veterans Administration had begun construction on the present Veterans Hospital. Many veterans who had been gassed in World War I and were in need of respiratory therapy began coming to Tucson after the war, due to the clean dry air. Over the following years the city continued to grow, with the population increasing to 20,292 in 1920 and 36,818 in 1940. In 2006 the population of Pima County, in which Tucson is located, passed one million while the City of Tucson's population was 535,000.
  Fact 1.0: By 1900, 7,531 people lived in Tucson.
  Fact 1.1: Tucson's population increased gradually to 13,913 in 1910.
  Fact 1.2: At about 1910, the U.S. Veterans Administration had begun construction on the present Veterans Hospital.
  Fact 1.3: Many veterans who had been gassed in World War I and were in need of respiratory therapy began coming to Tucson after the war.
  Fact 1.4: Veterans came to Tucson because of its clean dry air.
  Fact 1.5: Tucson's population increased to 20,292 in 1920.
  Fact 1.6: Tucson's population increased to 36,818 in 1940.
  Fact 1.7: In 2006, the population of Pima County, in which Tucson is located, passed one million.
  Fact 1.8: In 2006, the City of Tucson's population was 535,000.
Sentence 2: In 2005, Peterson was appointed to the cross-border transactions committee of the Arizona Department of Real Estate. The committee is focused on international real estate transactions between residents of Arizona and Mexico. In the same year, he was appointed as the chairman of the Technology Subcommittee of the 2006 Executive Bond Committee, by Phoenix Mayor Phil Gordon. The $850 million bond initiative was approved by voters in March 2006. He also financially supported the March 25, 2006, and April 10, 2006, reform marches organized by immigrants and he was a co-host at a June 1, 2006, fundraiser for Arizona Senatorial candidate Jim Pederson, featuring former president, Bill Clinton. Jeffrey held a fundraiser at his residence for Barack Obama featuring Democratic National Committee Chairman Howard Dean and actress Scarlett Johansson on August 21, 2008. Peterson was named as a co-host at an October 19, 2016 fundraising event for Democratic candidate Hillary Clinton featuring Chelsea Clinton at a private residence in Phoenix.In 2013, Peterson was appointed to the Board of Directors of the U.S. Philippines Society, a Washington, D.C. based private sector initiative chaired by U.S. Ambassador John Negroponte and former AIG Chairman Maurice "Hank" Greenberg. A prominent picture of Peterson with Benigno Aquino III, former President of the Philippines, was set at the Malacañang Palace and featured in a 2017 print publication.According to Maricopa County's property records, Peterson owned a residence in the same condominium as Arizona Senator John McCain.
  Fact 2.0: In 2005, Peterson was appointed to the cross-border transactions committee of the Arizona Department of Real Estate.
  Fact 2.1: The cross-border transactions committee focuses on international real estate transactions between residents of Arizona and Mexico.
  Fact 2.2: In 2005, Peterson was appointed chairman of the Technology Subcommittee of the 2006 Executive Bond Committee, by Phoenix Mayor Phil Gordon.
  Fact 2.3: The $850 million bond initiative was approved by voters in March 2006.
  Fact 2.4: Peterson financially supported the March 25, 2006 and April 10, 2006 reform marches organized by immigrants.
  Fact 2.5: Peterson was a co-host at a June 1, 2006 fundraiser for Arizona Senatorial candidate Jim Pederson, featuring former president Bill Clinton.
  Fact 2.6: Jeffrey held a fundraiser at his residence for Barack Obama on August 21, 2008, featuring Democratic National Committee Chairman Howard Dean and actress Scarlett Johansson.
  Fact 2.7: Peterson was named a co-host at an October 19, 2016 fundraising event for Democratic candidate Hillary Clinton, featuring Chelsea Clinton at a private residence in Phoenix.
  Fact 2.8: In 2013, Peterson was appointed to the Board of Directors of the U.S. Philippines Society.
  Fact 2.9: The U.S. Philippines Society is a Washington, D.C. based private sector initiative chaired by U.S. Ambassador John Negroponte and former AIG Chairman Maurice 'Hank' Greenberg.
  Fact 2.10: A prominent picture of Peterson with Benigno Aquino III, former President of the Philippines, was set at the Malacañang Palace.
  Fact 2.11: The picture of Peterson with Benigno Aquino III was featured in a 2017 print publication.
  Fact 2.12: According to Maricopa County's property records, Peterson owned a residence in the same condominium as Arizona Senator John McCain.

Retrieved items:
<item 1>
Mexico City
Mexico City is one of the most important economic hubs in Latin America. The city proper (Federal District) produces 15.8% of the country's gross domestic
product. According to a study conducted by PwC, Mexico City had a GDP of $390 billion, ranking it as the eighth richest city in the world after the greater
metropolitan areas of Tokyo, New York City, Los Angeles, Chicago, Paris, London and Osaka/Kobe (and the richest in the whole of Latin America). Excluding the
rest of the Mexican economy, Mexico City alone would rank as the 30th largest economy in the world. Mexico City is the greatest contributor to the country's
industrial GDP (15.8%) and also the greatest contributor to the country's GDP in the service sector (25.3%). Due to the limited non-urbanized space at the
south—most of which is protected through environmental laws—the contribution of the Federal District in agriculture is the smallest of all federal entities in
the country. Mexico City has one of the world's fastest-growing economies and its GDP is set to double by 2020.
</item 1>

<item 2>
Chihuahua (state)
The state has one city with a population exceeding one million: Ciudad Juárez. Ciudad Juárez is ranked eighth most populous city in the country and Chihuahua
City was ranked 16th most populous in Mexico. Chihuahua (along with Baja California) is the only state in Mexico to have two cities ranked in the top 20 most
populated. El Paso and Ciudad Juárez comprise one of the largest binational metropolitan areas in the world with a combined population of 2.4 million. In fact,
Ciudad Juárez is one of the fastest growing cities in the world in spite of the fact that it is "the most violent zone in the world outside of declared war
zones". For instance, a few years ago the Federal Reserve Bank of Dallas published that in Ciudad Juárez "the average annual growth over the 10-year period
1990–2000 was 5.3 percent. Juárez experienced much higher population growth than the state of Chihuahua and than Mexico as a whole".
</item 2>

<item 3>
Oklahoma
Oklahoma had 598 incorporated places in 2010, including four cities over 100,000 in population and 43 over 10,000. Two of the fifty largest cities in the United
States are located in Oklahoma, Oklahoma City and Tulsa, and 65 percent of Oklahomans live within their metropolitan areas, or spheres of economic and social
influence defined by the United States Census Bureau as a metropolitan statistical area. Oklahoma City, the state's capital and largest city, had the largest
metropolitan area in the state in 2010, with 1,252,987 people, and the metropolitan area of Tulsa had 937,478 residents. Between 2000 and 2010, the cities that
led the state in population growth were Blanchard (172.4%), Elgin (78.2%), Jenks (77.0%), Piedmont (56.7%), Bixby (56.6%), and Owasso (56.3%).
</item 3>

<item 4>
Tucson, Arizona
Tucson is located 118 mi (190 km) southeast of Phoenix and 60 mi (97 km) north of the United States - Mexico border. The 2010 United States Census puts the
city's population at 520,116 with a metropolitan area population at 980,263. In 2009, Tucson ranked as the 32nd largest city and 52nd largest metropolitan area
in the United States. A major city in the Arizona Sun Corridor, Tucson is the largest city in southern Arizona, the second largest in the state after Phoenix.
It is also the largest city in the area of the Gadsden Purchase. As of 2015, The Greater Tucson Metro area has exceeded a population of 1 million.
</item 4>

<item 5>
Montana
Montana has a larger Native American population numerically and percentage-wise than most U.S. states. Although the state ranked 45th in population (according
to the 2010 U.S. Census), it ranked 19th in total native people population. Native people constituted 6.5 percent of the state's total population, the sixth
highest percentage of all 50 states. Montana has three counties in which Native Americans are a majority: Big Horn, Glacier, and Roosevelt. Other counties with
large Native American populations include Blaine, Cascade, Hill, Missoula, and Yellowstone counties. The state's Native American population grew by 27.9 percent
between 1980 and 1990 (at a time when Montana's entire population rose just 1.6 percent), and by 18.5 percent between 2000 and 2010. As of 2009, almost
two-thirds of Native Americans in the state live in urban areas.
</item 5>

<item 6>
Geneva, Nebraska
As of the census of 2000, there were 2,226 people, 957 households, and 618 families residing in the city. The population density was 1,486.5 people per square
mile (573.0/km²). There were 1,050 housing units at an average density of 701.2 per square mile (270.3/km²). The racial makeup of the city was 99.01% White,
0.04% African American, 0.27% Native American, 0.45% from other races, and 0.22% from two or more races. Hispanic or Latino of any race were 0.81% of the
population.
</item 6>

<item 7>
Atlantic City, New Jersey
At the 2010 United States Census, there were 39,558 people, 15,504 households, and 8,558 families residing in the city. The population density was 3,680.8 per
square mile (1,421.2/km2). There were 20,013 housing units at an average density of 1,862.2 per square mile (719.0/km2). The racial makeup of the city was
26.65% (10,543) White, 38.29% (15,148) Black or African American, 0.61% (242) Native American, 15.55% (6,153) Asian, 0.05% (18) Pacific Islander, 14.03% (5,549)
from other races, and 4.82% (1,905) from two or more races. Hispanics or Latinos of any race were 30.45% (12,044) of the population.
</item 7>

<item 8>
Jersey City, New Jersey
Jersey City is the second-most - populous city in the U.S. state of New Jersey, after Newark. It is the seat of Hudson County as well as the county's largest
city. As of 2016, the Census Bureau's Population Estimates Program calculated that Jersey City's population was 264,152, with the largest population increase of
any municipality in New Jersey since 2010, an increase of about 6.7% from the 2010 United States Census, when the city's population was at 247,597, ranking the
city the 77th - largest in the nation.
</item 8>

<item 9>
Oklahoma City
Oklahoma City is the capital and largest city of the state of Oklahoma. The county seat of Oklahoma County, the city ranks 27th among United States cities in
population. The population grew following the 2010 Census, with the population estimated to have increased to 620,602 as of July 2014. As of 2014, the Oklahoma
City metropolitan area had a population of 1,322,429, and the Oklahoma City-Shawnee Combined Statistical Area had a population of 1,459,758 (Chamber of
Commerce) residents, making it Oklahoma's largest metropolitan area. Oklahoma City's city limits extend into Canadian, Cleveland, and Pottawatomie counties,
though much of those areas outside of the core Oklahoma County area are suburban or rural (watershed). The city ranks as the eighth-largest city in the United
States by land area (including consolidated city-counties; it is the largest city in the United States by land area whose government is not consolidated with
that of a county or borough).
</item 9>

<item 10>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 10>

<item 11>
Detroit
Detroit (/dᵻˈtrɔɪt/) is the most populous city in the U.S. state of Michigan, the fourth-largest city in the Midwest and the largest city on the United
States–Canada border. It is the seat of Wayne County, the most populous county in the state. Detroit's metropolitan area, known as Metro Detroit, is home to 5.3
million people, making it the fourteenth-most populous metropolitan area in the United States and the second-largest in the Midwestern United States (behind
Chicago). It is a major port on the Detroit River, a strait that connects the Great Lakes system to the Saint Lawrence Seaway. The City of Detroit anchors the
second-largest economic region in the Midwest, behind Chicago, and the thirteenth-largest in the United States.
</item 11>

<item 12>
Atlantic City, Wyoming
Atlantic City is a census-designated place (CDP) in Fremont County, Wyoming, United States. The population was 37 at the 2010 census. The community is a small
mining settlement in a gulch near South Pass in southwestern Wyoming. It was founded as a mining camp following the 1867 gold rush in the region. The town
declined following the end of the placer gold rush in the early 1870s, but continued to exist as advances in mining technology allowed further extraction of
gold. From the 1960s until 1983, it was the location of US Steel iron ore mine. The town is accessible by gravel roads from nearby Wyoming Highway 28.
</item 12>

<item 13>
San Diego
The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego
extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the
Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California
larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
</item 13>

<item 14>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 14>

<item 15>
San Diego
With an estimated population of 1,381,069 as of July 1, 2014, San Diego is the eighth-largest city in the United States and second-largest in California. It is
part of the San Diego–Tijuana conurbation, the second-largest transborder agglomeration between the US and a bordering country after Detroit–Windsor, with a
population of 4,922,723 people. San Diego is the birthplace of California and is known for its mild year-round climate, natural deep-water harbor, extensive
beaches, long association with the United States Navy and recent emergence as a healthcare and biotechnology development center.
</item 15>

<item 16>
Mexico
Other metropolises in the state include Guadalajara, Monterrey, Puebla, Toluca, Tijuana and León.
</item 16>

<item 17>
Las Cruces, New Mexico
Las Cruces, also known as ``The City of the Crosses '', is the seat of Doña Ana County, New Mexico, United States. As of the 2010 census the population was
97,618, and in 2015 the estimated population was 101,643, making it the second largest city in the state, after Albuquerque. Las Cruces is the largest city in
both Doña Ana County and southern New Mexico. The Las Cruces metropolitan area had an estimated population of 213,676 in 2014. It is the principal city of a
metropolitan statistical area which encompasses all of Doña Ana County and is part of the larger El Paso -- Las Cruces combined statistical area.
</item 17>

<item 18>
Mexico City
The Greater Mexico City has a gross domestic product (GDP) of US$411 billion in 2011, making Mexico City urban agglomeration one of the economically largest
metropolitan areas in the world. The city was responsible for generating 15.8% of Mexico's Gross Domestic Product and the metropolitan area accounted for about
22% of total national GDP. As a stand-alone country, in 2013, Mexico City would be the fifth-largest economy in Latin America—five times as large as Costa
Rica's and about the same size as Peru's.
</item 18>

<item 19>
Montana
Of Montana's 20 largest cities, Polson (15.7 percent), Havre (13.0 percent), Great Falls (5.0 percent), Billings (4.4 percent), and Anaconda (3.1 percent) had
the greatest percentage of Native American residents in 2010. Billings (4,619), Great Falls (2,942), Missoula (1,838), Havre (1,210), and Polson (706) have the
most Native Americans living there. The state's seven reservations include more than twelve distinct Native American ethnolinguistic groups.
</item 19>

<item 20>
Friend, Nebraska
As of the census of 2000, there were 1,174 people, 475 households, and 326 families residing in the city. The population density was 1,473.4 people per square
mile (566.6/km²). There were 516 housing units at an average density of 647.6 per square mile (249.0/km²). The racial makeup of the city was 98.64% White, 0.26%
Native American, 0.34% from other races, and 0.77% from two or more races. Hispanic or Latino of any race were 0.85% of the population.
</item 20>
=== END ITEM id=bbaaaae6fabdeda8 ===
