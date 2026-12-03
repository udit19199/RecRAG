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

=== ITEM id=4e36fb3bb6e7261c ===
Gold sentences and facts:
Sentence 0: A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales for the F - Sport variants starting in July of the same year.
  Fact 0.0: A facelift was designed through late 2010.
  Fact 0.1: The facelift was patented on 7 January 2011.
  Fact 0.2: The facelift was patented under design registration number 001845801 - 0004.
  Fact 0.3: The facelift was unveiled at the March 2012 Geneva Motor Show.
  Fact 0.4: The facelift came with new wheels, interior colors, new head and tail lamps and new grilles.
  Fact 0.5: New LED running lights were introduced with the facelift.
  Fact 0.6: The F Sport was introduced.
  Fact 0.7: The F Sport has a honeycomb grille, an 8 - speed automatic transmission, and a unique sporty interior.
  Fact 0.8: In the US, the new model uses the Lexus Enform telematics system.
  Fact 0.9: The Lexus Enform telematics system includes the Safety Connect SOS system and Shazam tagging.
  Fact 0.10: Sales of the RX 350 and RX 450h began worldwide in April 2012.
  Fact 0.11: Sales of the F - Sport variants started in July 2012.
Sentence 1: Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
  Fact 1.0: Scion is a discontinued marque of Toyota.
  Fact 1.1: Scion started in 2003.
  Fact 1.2: Scion was designed as an extension of Toyota's efforts to appeal towards younger customers.
  Fact 1.3: The Scion brand primarily featured sports compact vehicles.
  Fact 1.4: The Scion sports compact vehicles were primarily badge engineered from Toyota's international models.
  Fact 1.5: The Scion brand featured a simplified 'pure price' model.
  Fact 1.6: The Scion brand eschewed trim levels in favor of offering a single trim for each vehicle.
  Fact 1.7: The Scion brand offered a range of factory and aftermarket options for buyers to personalize their vehicle.
  Fact 1.8: The 'Scion' name means the descendant of a family or heir.
  Fact 1.9: The 'Scion' name refers both to the brand's cars and their owners.
  Fact 1.10: The Scion brand first soft launched in the United States at selected Toyota dealers in California in June 2003.
  Fact 1.11: The Scion brand expanded nationwide in the United States by February 2004.
  Fact 1.12: Scion expanded into Canada in 2010.
  Fact 1.13: To target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
Sentence 2: Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan, affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to distinguish themselves from their mass-market brands.
  Fact 2.0: Some buyers lamented the small size of the first Japanese compacts.
  Fact 2.1: Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota Corona Mark II, the Toyota Cressida, the Mazda 616 and the Datsun 810.
  Fact 2.2: These larger cars added passenger space and amenities such as air conditioning, power steering, AM-FM radios, and even power windows and central locking.
  Fact 2.3: These larger cars added these amenities without increasing the price of the vehicle.
  Fact 2.4: A decade after the 1973 oil crisis, Honda, Toyota and Nissan were affected by the 1981 voluntary export restraints.
  Fact 2.5: Honda, Toyota and Nissan opened US assembly plants.
  Fact 2.6: Honda, Toyota and Nissan established their luxury divisions (Acura, Lexus and Infiniti, respectively).
  Fact 2.7: The luxury divisions were established to distinguish Honda, Toyota and Nissan from their mass-market brands.

Retrieved items:
<item 1>
Acura RL
The first-generation Acura RL was a rebadged version of the third-generation Honda Legend, and was first introduced to the North American market in 1996, to
replace the second-generation Acura Legend. The second-generation Acura RL was a rebadged version of the fourth-generation Honda Legend, introduced to the North
American market in September 2004, as a 2005 model. This iteration of the RL received an extensive mid-generational facelift for the 2009 model year, and a
further update for 2011. The third-generation debuted for the 2014 model year as the Acura RLX.
</item 1>

<item 2>
Acura RDX
Second generation Acura RDX 2013 Acura RDX Overview Production Mar 2012 -- present Model years 2013 -- present Assembly East Liberty, Ohio, United States East
Liberty Auto Plant Powertrain Engine 3.0 L J30Y1 V6 (China Only) 3.5 L J35Y V6 Transmission 6 - speed automatic Dimensions Wheelbase 105.7 inches (9 foot 6
inches Length 183.7 inches (16 ft 7 inches Width 73 inches (6 foot 7 inches) Height 64.2 inches (5 foot 8 inches Curb weight 3,717 lb (1,686 kg) (FWD) 3,838 lb
(1,741 kg) (AWD)
</item 2>

<item 3>
Acura RLX
The Acura RLX is a full-size luxury sedan manufactured by Honda and sold under their Acura division, released in 2013. Succeeding the Acura RL, the RLX offers
two versions, a front-wheel drive base model equipped with Acura's Precision All-Wheel Steer (P-AWS) four-wheel steering system, and a hybrid variant featuring
SH-AWD that serves as Acura's flagship. The JDM version, the Honda Legend, is only offered with the SH-AWD powertrain.
</item 3>

<item 4>
Datsun 1500, 1600, 2000 Roadster
The Datsun 1500/1600/2000 Roadster, also known as the Datsun Fairlady in certain markets, is a sports car produced by Datsun in Japan from 1961 to 1970. It made
its debut at the Tokyo Motor show in 1961, several months before the roll-out of the MGB.
</item 4>

<item 5>
Short Scion
The Short S.16 Scion and Scion II were 1930s British two-engine, cantilever monoplanes built by Short Brothers and (under licence) by Pobjoy Airmotors and
Aircraft Ltd. in Rochester, Kent between 1933 and 1937. Altogether 22 Scion/Scion II aircraft were built and they provided useful service to operators working
from small airstrips/water courses in many parts of the globe, including Europe, the Near and Middle East, Sierra Leone, Papua New Guinea and Australia. Many
were impressed into the RAF during the Second World War, providing pilot ferry services, anti-aircraft co-operation and radar calibration duties. Of the
civilian Scions, at least two were still operating in Australia in 1966, one having been re-engined with de Havilland Gipsy Minor engines.
</item 5>

<item 6>
Toyota Racing Development
Toyota Racing Development (also known by its abbreviation TRD) is the in - house tuning shop for all Toyota, Lexus and formerly Scion cars. TRD is responsible
both for improving street cars for more performance and supporting Toyota's racing interests around the world. TRD produces various tuning products and
accessories, including performance suspension components, superchargers, and wheels. TRD parts are available through Toyota dealers, and are also available as
accessories on brand - new Toyotas and Scions. Performance parts for Lexus vehicles are now labeled as F - Sport and performance Lexus models are labeled F to
distinguish Lexus's F division from TRD.
</item 6>

<item 7>
Acura Legend
The Acura Legend is a mid-size luxury/executive car manufactured by Honda. It was sold in the U.S., Canada, and parts of China under Honda's luxury brand,
Acura, from 1985 to 1995, as both a sedan, which was classified as a full-size car, and a coupe, which was classified as a mid-size car (similar to how the
Honda Accord is set up today). It was the first flagship sedan sold under the Acura nameplate, until being renamed in 1996 as the Acura 3.5RL. The 3.5RL was the
North American version of the KA9 series Honda Legend.
</item 7>

<item 8>
AMC Gremlin
The AMC Gremlin (also American Motors Gremlin) is an American subcompact automobile introduced in 1970, manufactured and marketed in a single, two-door body
style in America (1970-1978) by American Motors Corporation (AMC) — as well as in Mexico (1974-1978) by AMC's Vehículos Automotores Mexicanos (VAM) subsidiary.
</item 8>

<item 9>
Ferrari 575M Maranello
The Ferrari 575M Maranello (Type F133) is a two-seat, two-door, grand tourer manufactured by Italian automobile manufacturer Ferrari. Launched in 2002, it is
essentially an updated 550 Maranello featuring minor styling changes from Pininfarina. The 575M was replaced by the 599 GTB in the first half of 2006.
</item 9>

<item 10>
Genesis Motor
Genesis Motors is the luxury vehicle division of the South Korean vehicle manufacturer Hyundai Motor Group. Initially envisioned along with the plan for
Hyundai's new luxury sedan Hyundai Genesis in 2004, the Genesis brand was officially announced as a standalone marque on 4 November 2015.
</item 10>

<item 11>
1973 oil crisis
Some buyers lamented the small size of the first Japanese compacts, and both Toyota and Nissan (then known as Datsun) introduced larger cars such as the Toyota
Corona Mark II, the Toyota Cressida, the Mazda 616 and Datsun 810, which added passenger space and amenities such as air conditioning, power steering, AM-FM
radios, and even power windows and central locking without increasing the price of the vehicle. A decade after the 1973 oil crisis, Honda, Toyota and Nissan,
affected by the 1981 voluntary export restraints, opened US assembly plants and established their luxury divisions (Acura, Lexus and Infiniti, respectively) to
distinguish themselves from their mass-market brands.
</item 11>

<item 12>
Bristol 406
The Bristol 406 was a luxury car produced between 1958 and 1961 by British manufacturer Bristol Aeroplane Co. Their cars were constructed to very high
engineering standards and were intended to be long-lasting to justify their very high price. Buyers might arrange considerable changes to the specification of
their own particular vehicle. Bristol Aeroplane's car division later became Bristol Cars.
</item 12>

<item 13>
Jaguar E-Pace
The Jaguar E-Pace is a subcompact luxury crossover SUV produced by the British car manufacturer Jaguar Land Rover (JLR). It was officially revealed on 13 July
2017.
</item 13>

<item 14>
Acura ZDX
The Acura ZDX is a mid-size luxury crossover SUV developed by Honda for its upmarket brand Acura. The car was originally scheduled to be called the Acura MSX.
The ZDX debuted at the 2009 New York International Auto Show on April 8, 2009. The vehicle was also the first to be completely designed at Acura's southern
California design studio in Torrance.
</item 14>

<item 15>
Mercedes-Benz G-Class
The Mercedes - Benz G - Class, sometimes called G - Wagen (short for Geländewagen, ``cross country vehicle ''), is a mid-size four - wheel drive luxury SUV
manufactured by Magna Steyr (formerly Steyr - Daimler - Puch) in Austria and sold by Mercedes - Benz. In certain markets, it has been sold under the Puch name
as Puch G. The G - wagen is characterised by its boxy styling and body - on - frame construction. It uses three fully locking differentials, one of the few
vehicles to have such a feature. Despite the introduction of an intended replacement, the unibody SUV Mercedes - Benz GL - Class in 2006, the G - Class is still
in production and is one of the longest produced Mercedes - Benz in Daimler's history, with a span of 35 years. Only the Unimog surpasses it.
</item 15>

<item 16>
Scion bbX
The Scion bbX was first concept car to be revealed by Toyota for its daughter company, Scion. The concept was first shown at the New York International Auto
Show in 2003. As shown at the motor show, the bbX is very similar to the design of the Scion xB, sold for two generations from 2003 to 2015.
</item 16>

<item 17>
Pontiac Bonneville Special
The Pontiac Bonneville Special is a purpose-built concept car unveiled at the General Motors Motorama in 1954, the first 2-seater sports car Pontiac had ever
produced. Conceived by renowned designer Harley J. Earl and hand built by Homer C. LaGassey Jr. and Paul Gilland, the "Special" is a grand touring sport coupé
that incorporated innovative styling like a Plexiglas canopy with gull-wing windows on a sleek fiberglass body. The name "Bonneville" was meant to convey high
performance, inspired by a trip Earl had taken to Bonneville Salt Flats in Utah to observe speed trials there. It was the first GM vehicle to carry the name,
subsequently given to the Division's full-size performance car, the Bonneville, which carried it for 47 years.
</item 17>

<item 18>
Ford Corsair
The name Ford Corsair was used both for a car produced by Ford of Britain between 1963 and 1970 and for an unrelated Nissan based automobile marketed by Ford
Australia between 1989 and 1992.
</item 18>

<item 19>
Scion Fuse
The Scion Fuse is a concept car created under one of Toyota's brands, Scion. The Fuse was built by Five Axis Models in Huntington Beach, CA with assistance from
MillenWorks. It was first introduced at the 2006 New York International Auto Show. According to Scion, the Fuse is a 2-door coupe with 4 seats and swan doors
for clearer ground clearance.
</item 19>

<item 20>
Datsun DC-3
The Datsun DC-3 was a lightweight automobile produced by Nissan and sold under the Datsun brand in 1952. The series was a predecessor to the Fairlady sports
cars, and succeeded the pre-war Road Star. It was powered by the 860 cc Nissan D10 straight-four engine which produced and could propel the DC-3 to . The side
badges read "Datsun 20" ("20" meaning 20PS). Leaf springs were used in the suspension, and a three-speed manual transmission was specified. Four people could
ride in the DC-3. Only 50 DC-3s were ever built; of these, 30 were sold (the remaining cars were converted back into trucks). A variant of the DC-3 was the
Datsun 5147 pickup.
</item 20>

<item 21>
BMW 1 Series
The first generation was produced in hatchback, coupe and convertible body styles. Since the second generation (introduced in 2013), the coupé and convertible
models have been marketed as the 2 Series, therefore the 1 Series range no longer includes these body styles. A sedan model became available for the Chinese
market in 2017.
</item 21>

<item 22>
Toyopet Master
The Toyopet Master, introduced in January 1955, is a passenger car that was an update to the SF/RH model with a modernized body. As for its predecessor, it has
a ladder frame with leaf sprung front and rear axles. The Toyopet Master was an evolution of an earlier Toyota sedan called the Toyota SF/RH model (also known
as the Super), and was sold in parallel with the first Toyota Crown. The more conservative Master was introduced as a frugally equipped version meant for taxi
usage. The Master and Crown shared the same R-series engine, which produces in the Master. It was sold at a chain of Toyota Japan dealerships called "Toyota
Store", next to the more upscale Crown, which was intended as a private purchase alternative to the Master.
</item 22>

<item 23>
Datsun Sports
The Datsun Sports (called Datsun Fairlady in the Japanese and Australian markets), was a series of roadsters produced by Nissan in the 1960s. The series was a
predecessor to the Z-car in the Fairlady line, and offered a competitor to the European MG, Triumph, Fiat and Alfa Romeo sports cars. The line began with the
1959 S211 and continued through 1970 with the SP311 and SR311 lines.
</item 23>

<item 24>
HPD ARX-03
The HPD ARX-03a, ARX-03b, and ARX-03c are Le Mans Prototypes race cars developed by Honda Performance Development in 2012. The 03a model utilizes a Honda V8
engine for use in the LMP1 category, while the 03b uses a turbocharged V6 engine for the LMP2 category. Three teams have already announced their use of the
ARX-03 in the FIA World Endurance Championship and the American Le Mans Series, as well as at the 24 Hours of Le Mans. Muscle Milk Pickett Racing have purchased
an 03a for use in the American Le Mans Series, joined by two 03bs for Level 5 Motorsports. In the FIA World Endurance Championship, Strakka Racing and JRM
Racing will campaign a single 03a each, joined by a single-car 03b entry by Starworks Motorsport in LMP2.
</item 24>

<item 25>
Scion xD
The Scion xD is a five-door subcompact hatchback marketed in the U.S. and Canada by Japanese manufacturer Toyota beginning with the 2008 model year — replacing
the xA. The Scion xD and the second generation xB were first shown to the public on February 8, 2007 at the Chicago Auto Show. The xD appeared in Scion
showrooms in mid-2007 in the USA and in 2011 for Canada. The Scion xD was discontinued in 2014, and was succeeded by the Toyota C-HR in 2017.
</item 25>

<item 26>
Hyundai Trago
The Hyundai Trago (hangul:현대 트라고) is a line of heavy-duty commercial vehicle by Hyundai Motor Company in luxury commercial vehicle. The range was primarily
available as luxury cargo and dump truck, tractor. Its model truck name is 'Hyundai', but in USA and Canada it was known as Bering HD or Bering HDMX, and Korea
truck based it was known as Hyundai New Power Truck.
</item 26>

<item 27>
Acura EL
The Acura EL is a subcompact executive car that was built at Honda's Alliston, Ontario, plant, and also the first Acura built in Canada. The EL is a
badge-engineered Honda Civic with a higher level of features.
</item 27>

<item 28>
Nissan Armada
On February 10, 2016, Nissan unveiled the second generation Armada at the Chicago Auto Show, and went on sale in August 2016 as a 2017 model. This version is
based on the Nissan Patrol and Infiniti QX80, and is assembled in Japan, except for the Endurance V8 engine, which is assembled in Decherd, Tennessee. The
Armada grew in length and width, but the wheelbase and height were moderately reduced. In addition to the Endurance V8, a seven - speed transmission was
introduced to improve fuel economy, acceleration and torque, along with an increase in horsepower from 317 to 390 hp at 5,200 rpm. The exterior moderately
differs from the updated Patrol, that was introduced in early 2014. As with the previous generation, the Armada continued to offer 2WD and 4WD and available in
SV, SL, and Platinum trims.
</item 28>

<item 29>
RX J1856.5−3754
RX J1856.5−3754 (also called RX J185635−3754, RX J185635−375, and various other designations) is a nearby neutron star in the constellation Corona Australis.
</item 29>

<item 30>
Toyopet Master
The Toyopet Master range also included the Masterline RR16 pickup, the Masterline RR17 van and the Masterline RR19 double pickup (with two rows of seats). They
were introduced in November 1955, originally only as a single-cab pickup and a van. The double pickup was added in August 1956, around which time the engine was
upgraded to provide . These replaced the SG commercial models and were the first car-based trucks to enter production in Japan. The Masterline commercial models
were carried over after the discontinuation of the Master. They were built until replaced by a new Crown-based Masterline in March 1959, for the Toyota Store
sales channel. A smaller Coronaline version was also developed to be sold through Toyopet dealers.
</item 30>

<item 31>
Pontiac Firebird
Pontiac Firebird Trans Am Overview Manufacturer General Motors Production 1969 -- 2002 Body and chassis Class Pony car, Muscle car Body style 2 - door
convertible 1969, 1987 -- 1989 Pontiac sanctioned special edition, 1991 -- 1992, 1994 -- 2002 2 - door coupe 1969 -- 2002 Layout FR layout Platform F - body
</item 31>

<item 32>
Scion (automobile)
Scion is a discontinued marque of Toyota that started in 2003. It was designed as an extension of its efforts to appeal towards younger customers. The Scion
brand primarily featured sports compact vehicles (primarily badge engineered from Toyota's international models), a simplified "pure price" model, and eschewed
trim levels in favor of offering a single trim for each vehicle with a range of factory and aftermarket options for buyers to choose from to personalize their
vehicle. The "Scion" name, meaning the descendant of a family or heir, refers both to the brand's cars and their owners. The brand first soft launched in the
United States at selected Toyota dealers in the state of California in June 2003, before expanding nationwide by February 2004. In 2010, Scion expanded into
Canada. In an effort to target the generation Y demographic, Scion primarily relied on guerrilla and viral marketing techniques.
</item 32>

<item 33>
Acura MDX
The Acura MDX, or Honda MDX as known in Japan and Australia (only the first generation was imported), is a mid-size three-row luxury crossover, produced by the
Japanese automaker Honda under its Acura luxury nameplate since 2000. The alphanumeric moniker stands for "Multi-Dimensional luxury". According to Honda, the
MDX is the best-selling three-row luxury crossover of all time, with cumulative U.S. sales expected to surpass 700,000 units before the end of 2014. It has
ranked as the second-best selling luxury crossover after the Lexus RX, which offers only two rows of seats.
</item 33>

<item 34>
1973 oil crisis
The crisis reduced the demand for large cars. Japanese imports, primarily the Toyota Corona, the Toyota Corolla, the Datsun B210, the Datsun 510, the Honda
Civic, the Mitsubishi Galant (a captive import from Chrysler sold as the Dodge Colt), the Subaru DL, and later the Honda Accord all had four cylinder engines
that were more fuel efficient than the typical American V8 and six cylinder engines. Japanese imports became mass-market leaders with unibody construction and
front-wheel drive, which became de facto standards.
</item 34>

<item 35>
Nissan Fuga
The Nissan Fuga (Japanese: 日産・フーガ "Nissan Fūga") is a mid-size luxury sedan produced by Japanese automaker Nissan since October 2004. It is built on a wider,
stretched wheelbase version of the Nissan FM platform. After the Nissan Cima and Nissan President were discontinued in August 2010, the Fuga became Nissan's
flagship vehicle. In North America and Europe, the Fuga is sold as the second and third-generation Infiniti M (Q70 from 2014), where it has been the flagship of
the Infiniti luxury division of Nissan since 2006.
</item 35>

<item 36>
Acura RL
The Acura RL is a mid-sized / executive luxury car that was manufactured by the Acura division of Honda for the 1996–2012 model years over two generations. The
RL was the flagship of the marque, having succeeded the Acura Legend, and was replaced in 2013 by the Acura RLX. All models of the Legend, RL and RLX lines have
been adapted from the Japanese domestic market Honda Legend. The model name "RL" is an abbreviation for "Refined Luxury."
</item 36>

<item 37>
Infiniti Q45
The Infiniti Q45 is a full-size luxury car which was sold by Nissan's Infiniti brand from 1989 until 2006. It is a rear wheel drive, four-door sedan powered by
a V8 engine. Early generations were based on the automaker's Japanese-market flagship sedan, the Nissan President, while models produced after 1996 were based
on the slightly smaller Nissan Cima. Exports of the Q45 ceased after 2006, but the Cima continued to be sold in Japan until August 2010, when production of both
the Cima and President ended.
</item 37>

<item 38>
Infiniti J30
The Infiniti J30, or Nissan Leopard J Ferie in Japan, was a rear wheel drive luxury car. The J30 went into production on April 7, 1992 as a 1993 model to
replace the M30 (which was a coupe), and was launched in the United States after its competitor, the Lexus GS. The car was designed to slot between the smaller
G20 and the larger Q45, as Infiniti's first mid-size sedan to compete directly with the Acura Legend. Also, it was fairly small but featured rounded styling
uncharacteristic of the crowded executive car class, that is now reminiscent of a four-door coupé. Chief designer for the J30 was Jerry Hirshberg, president of
Nissan Design International (NDI) and exterior designer Doug Wilson in 1988-1989. Design work was frozen in 1989. In a promotional video produced in 1994, it
was referred to as a "personal luxury sedan" as attempt to define it as a four-door coupé. It has the round looks of the Nissan Altima/Bluebird U13.
</item 38>

<item 39>
Mercedes-Benz G-Class
The Mercedes - Benz G - Class, sometimes called G - Wagen (short for Geländewagen, ``cross country vehicle ''), is a mid-size four - wheel drive luxury SUV
manufactured by Magna Steyr (formerly Steyr - Daimler - Puch) in Austria and sold by Mercedes - Benz. In certain markets, it has been sold under the Puch name
as Puch G. The G - wagen is characterized by its boxy styling and body - on - frame construction. It uses three fully locking differentials, one of the few
vehicles to have such a feature. Despite the introduction of an intended replacement, the unibody SUV Mercedes - Benz GL - Class in 2006, the G - Class is still
in production and is one of the longest produced Mercedes - Benz in Daimler's history, with a span of 35 years. Only the Unimog surpasses it.
</item 39>

<item 40>
Lexus RX
A facelift was designed through late 2010 and patented on 7 January 2011 under design registration number 001845801 - 0004. The facelift was unveiled at the
March 2012 Geneva Motor Show with new wheels, interior colors, new head and tail lamps and new grilles. New LED running lights were introduced as well. The F
Sport was introduced, with a honeycomb grille, 8 - speed automatic transmission, and a unique sporty interior. In the US, the new model uses the Lexus Enform
telematics system, which includes the Safety Connect SOS system and Shazam tagging. Sales began worldwide in April 2012 for the RX 350 and RX 450h, with sales
for the F - Sport variants starting in July of the same year.
</item 40>

<item 41>
Infiniti Kuraza
The Infiniti Kuraza is a concept car designed by Nissan, under the Infiniti brand at the Nissan Technical Center in Atsugi, Japan, headed by product design
director Kojii Nagano. It made its world debut in Detroit, at the 2005 North American International Auto Show. The Infiniti Kuraza ultimately never made it to
production.
</item 41>

<item 42>
Nissan Rogue
Nissan Rogue 2014 S AWD Overview Production 2013 -- present Assembly Smyrna, Tennessee, United States (Nissan USA) Designer Keisuke Otsuki Body and chassis
Platform Nissan CMF platform (CMF - CD) Related Nissan Rogue Nissan Qashqai Renault Koleos Powertrain Engine Petrol 2.0 L MR20DD 143 hp (106 kW) I4 (144 hp for
X-Trail Hybrid) 2.5 L QR25DE 170 hp (126 kW) I4 Diesel 2.0 L 177 bhp (130kW) I4) 1.6 L Y9M 130 bhp (96 kW) I4 Transmission 6 - speed manual 6 - speed automatic
CVT Dimensions Wheelbase 2,705 mm (106.5 in) Length 4,641 mm (182.7 in) Width 1,820 mm (71.65 in) Height 1,709 mm (67.3 in) Chronology Predecessor Nissan
Qashqai + 2 (7 passenger models only)
</item 42>

<item 43>
Bristol 403
The Bristol 403 is a luxury car which was produced from 1953 to 1955 by British manufacturer Bristol Aeroplane Co. (whose car division later became Bristol
Cars). The 403 was the third of the eventual five series of Bristols powered by the BMW-derived pushrod straight-six engine. It replaced the Bristol 401 and 402
in 1953 and continued in production for two years.
</item 43>

<item 44>
Daihatsu Charmant
The Daihatsu Charmant is a subcompact sedan built by Daihatsu of Japan, based on the Toyota Corolla. It was replaced by the Daihatsu Applause. The Charmant was
originally a spin-off of the Toyota Corolla of the 1970s; model changes paralleled those of the Corolla. All Charmants were fitted with Toyota inline-four
engines, ranging from 1.2 to 1.6 litres. The word "charmant" is French for charming.
</item 44>

<item 45>
PD-4501 Scenicruiser
The GMC PD-4501 Scenicruiser, manufactured by General Motors for The Greyhound Corporation, was a three-axle monocoque two-level coach used by Greyhound from
July 1954 into the mid-70's. 1,001 were made between 1954 and 1956.
</item 45>

<item 46>
Nissan Rogue
The Nissan Rogue is a compact crossover SUV produced by the Japanese automaker Nissan. It made its debut in October 2007 for the 2008 model year. The current
model, the second generation launched in 2013, is the North American version of the Nissan X-Trail. It is currently Nissan's best - selling vehicle in the
United States.
</item 46>

<item 47>
Toyota
From September 1947, Toyota's small - sized vehicles were sold under the name ``Toyopet ''(トヨペット). The first vehicle sold under this name was the Toyopet SA,
but it also included vehicles such as the Toyopet SB light truck, Toyopet Stout light truck, Toyopet Crown, Toyopet Master, and the Toyopet Corona. The word``
Toyopet (Japanese article)'' was a nickname given to the Toyota SA due to its small size, as the result of a naming contest the Toyota Company organized in
1947. However, when Toyota eventually entered the American market in 1957 with the Crown, the name was not well received due to connotations of toys and pets.
The name was soon dropped for the American market, but continued in other markets until the mid-1960s.
</item 47>

<item 48>
Nissan Actic
The Nissan Actic was a concept car design study by Nissan Design America in La Jolla, California, and presented at the 2004 North American International Auto
Show. The vehicle itself is a crossover SUV style, with smooth, bullet-shaped bodywork that looks vaguely like a small Nissan Murano.
</item 48>

<item 49>
Scion xB
The Scion xB is a compact car (subcompact car in its first generation) made by Toyota for the United States market and sold under their youth-oriented Scion
brand. It is a box-shaped, 5-door hatchback.
</item 49>

<item 50>
Lincoln Town Car
Lincoln Town Car Overview Manufacturer The Lincoln Motor Company (Ford Motor Company) Production 1980 -- 2011 Model years 1981 -- 2011 Body and chassis Class
Full - size luxury car (F) Layout FR layout Platform Ford Panther platform Related Mercury Grand Marquis Ford Crown Victoria Chronology Predecessor Lincoln
Continental (1980) Successor Lincoln MKS (full - size sedan) Lincoln Continental (2017)
</item 50>
=== END ITEM id=4e36fb3bb6e7261c ===

=== ITEM id=5c238c2e3c8f9ade ===
Gold sentences and facts:
Sentence 0: Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a return train ticket to Venice.[citation needed]
  Fact 0.0: Pope Pius XII died on 9 October 1958.
  Fact 0.1: Following the death of Pope Pius XII, Roncalli watched the live funeral on his last full day in Venice on 11 October.
  Fact 0.2: Roncalli's journal was specifically concerned with the funeral.
  Fact 0.3: Roncalli's journal was concerned with the abused state of the late pontiff's corpse.
  Fact 0.4: Roncalli left Venice for the conclave in Rome well aware that he was papabile.
  Fact 0.5: Roncalli was elected after eleven ballots to succeed the late Pius XII.
  Fact 0.6: Roncalli's election came as no surprise to him.
  Fact 0.7: Roncalli had arrived at the Vatican with a return train ticket to Venice.
Sentence 1: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 1.0: The Martyrdom of Saint Lawrence is a 1558 painting by Titian.
  Fact 1.1: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 1.2: Philip II of Spain was so impressed by The Martyrdom of Saint Lawrence that he commissioned a second version in 1567.
  Fact 1.3: The second version of The Martyrdom of Saint Lawrence was commissioned for the basilica at El Escorial.
Sentence 2: Flora is an oil painting by Italian late Renaissance painter Titian, dated to around 1515 and now held at the Uffizi Gallery in Florence.
  Fact 2.0: Flora is an oil painting by Italian late Renaissance painter Titian.
  Fact 2.1: Flora is dated to around 1515.
  Fact 2.2: Flora is now held at the Uffizi Gallery in Florence.

Retrieved items:
<item 1>
Mary Birdsall
Her Richmond home is a model of progressive architecture as espoused by Catherine Beecher, and is listed on the National Register of Historic Places. Birdsall
died in Philadelphia in 1894 and was interred at Earlham Cemetery in Richmond.
</item 1>

<item 2>
Pope Paul VI
He saw himself as a humble servant for a suffering humanity and demanded significant changes of the rich in North America and Europe in favour of the poor in
the Third World. His positions on birth control, promulgated most famously in the 1968 encyclical Humanae vitae, and other political issues, were often
controversial, especially in Western Europe and North America.
</item 2>

<item 3>
Innocenzo Ferrieri
Innocenzo Ferrieri (1810–1887) was an Italian cardinal of the Roman Catholic Church. Ferrieri was appointed Titular Archbishop of Side on 4 October 1847. He was
elevated to Cardinal on 13 March 1868 by Pope Pius IX and appointed Cardinal-Priest of the Cardinal Titular Church of Santa Cecilia on 24 September 1868.
</item 3>

<item 4>
History of Rome
At the peak of Roman imperial power in the 2nd century, the population of the city numbered about a million people, a size that it never attained again until
its becoming the capital of the Republic of Italy in 1946; close to three percent of the population of the empire lived within its limits. Following the Crisis
of the Third Century and the transfer of the imperial capital to Constantinople in AD 330, Rome entered a period of gradual decline.
</item 4>

<item 5>
Eugene P. Ruehlmann
Born in Cincinnati, Ohio, Ruehlmann served in the United States Marine Corps during World War II. Ruehlmann then received his bachelor's degree from the
University of Cincinnati and his law degree from Harvard Law School. He then practiced law. In 1959, Ruehlmann was elected to the Cincinnati City Council and
then served as Mayor of Cincinnati from 1967 to 1971. During his tenure as mayor he oversaw the building of Riverfront Stadium and helped bring the Cincinnati
Bengals to the city. He also made significant efforts to reach out to African American communities in the wake of race riots in 1967. He was a member of the
Republican Party. He died in Cincinnati, Ohio.
</item 5>

<item 6>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 6>

<item 7>
Bernhard Lichtenberg
The Blessed Bernhard Lichtenberg (3 December 1875 – 5 November 1943) was a German Roman Catholic priest and theologian, who died while in the custody of forces
of the Third Reich. He has been awarded the title of Righteous among the Nations and has been beatified by the Catholic Church.
</item 7>

<item 8>
Luigi Romanelli
He wrote tens of librettos, most of them for operas to be performed at La Scala in Milan. In the same city he was professor of declamation at the conservatory.
</item 8>

<item 9>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 9>

<item 10>
Reinhold Conrad Muschler
Reinhold Conrad Muschler aka Reno Muschler (9 August 1882 Berlin – 10 December 1957 Berlin), was a German botanist, explorer and writer, who worked on the
taxonomy of North African flora. He travelled extensively with Ernest Friedrich Gilg (1867–1933) and carried out a revision of the flora of Patagonia. His
parents were both well-known singers at the Court Opera in Berlin.
</item 10>

<item 11>
Jean Lambert-Rucki
Born in 1888 in Kraków, Poland, Jean Lambert-Rucki was the youngest of a large family. He was eleven years old when his father died suddenly. A child prodigy,
he earned a living by making portraits that surprised the Bourgeoisie of Kraków.
</item 11>

<item 12>
Jack London
Jack London's mother, Flora Wellman, was the fifth and youngest child of Pennsylvania Canal builder Marshall Wellman and his first wife, Eleanor Garrett Jones.
Marshall Wellman was descended from Thomas Wellman, an early Puritan settler in the Massachusetts Bay Colony. Flora left Ohio and moved to the Pacific coast
when her father remarried after her mother died. In San Francisco, Flora worked as a music teacher and spiritualist, claiming to channel the spirit of a Sauk
chief, Black Hawk.Biographer Clarice Stasz and others believe London's father was astrologer William Chaney. Flora Wellman was living with Chaney in San
Francisco when she became pregnant. Whether Wellman and Chaney were legally married is unknown. Most San Francisco civil records were destroyed by the extensive
fires that followed the 1906 earthquake; nobody knows what name appeared on her son's birth certificate.
</item 12>

<item 13>
Foligno Cathedral
Foligno Cathedral () is a Roman Catholic cathedral situated on the Piazza della Repubblica in the center of Foligno, Italy. The cathedral, built on the site of
an earlier basilica, is dedicated to the patron saint of the city, the martyr Felician of Foligno (San Feliciano), who was buried here in 251 AD. It is the seat
of the Bishop of Foligno.
</item 13>

<item 14>
Flora L. Thornton
Flora Laney Thornton (November 1, 1913 – May 7, 2010) was an American Broadway actress and philanthropist from Los Angeles, California.
</item 14>

<item 15>
Karl Popper
He worked in street construction for a short amount of time, but was unable to cope with the heavy labour. Continuing to attend university as a guest student,
he started an apprenticeship as cabinetmaker, which he completed as a journeyman. He was dreaming at that time of starting a daycare facility for children, for
which he assumed the ability to make furniture might be useful. After that he did voluntary service in one of psychoanalyst Alfred Adler's clinics for children.
In 1922, he did his matura by way of a second chance education and finally joined the University as an ordinary student. He completed his examination as an
elementary teacher in 1924 and started working at an after-school care club for socially endangered children. In 1925, he went to the newly founded
Pädagogisches Institut and continued studying philosophy and psychology. Around that time he started courting Josefine Anna Henninger, who later became his
wife.
</item 15>

<item 16>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 16>

<item 17>
Nino Rota
Giovanni ``Nino ''Rota (3 December 1911 -- 10 April 1979) was an Italian composer, pianist, conductor and academic who is best known for his film scores,
notably for the films of Federico Fellini and Luchino Visconti. He also composed the music for two of Franco Zeffirelli's Shakespeare films, and for the first
two films of Francis Ford Coppola's Godfather trilogy, receiving the Academy Award for Best Original Score for The Godfather Part II (1974).
</item 17>

<item 18>
Karl Popper
In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University
College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the
Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to
become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific
method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he
remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last
months of her life; she died in November that year.
</item 18>

<item 19>
Michael F. Flaherty
Michael F. Flaherty (born 1969) is an at-large member of the Boston City Council. Flaherty is a member of the United States Democratic Party. He was elected
Boston City Council Vice President in 2001 and Boston City Council President from 2002 to 2006.
</item 19>

<item 20>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 20>

<item 21>
Statue of Pope Clement X
The Statue of Pope Clement X is one of the final sculptural works executed by the Italian artist Gian Lorenzo Bernini. It depicts Pope Clement X in the act of
benediction, and is housed in the Galleria Nazionale d'Arte Antica in the Palazzo Barberini, Rome.
</item 21>

<item 22>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 22>

<item 23>
José Antunes Sobrinho
Brasília has also been the focus of modern-day literature. Published in 2008, The World In Grey: Dom Bosco's Prophecy, by author Ryan J. Lucero, tells an
apocalypticle story based on the famous prophecy from the late 19th century by the Italian saint Don Bosco. According to Don Bosco's prophecy: "Between
parallels 15 and 20, around a lake which shall be formed; A great civilization will thrive, and that will be the Promised Land." Brasília lies between the
parallels 15° S and 20° S, where an artificial lake (Paranoá Lake) was formed. Don Bosco is Brasília's patron saint.
</item 23>

<item 24>
Jesus Varela
Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic
Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever
sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
</item 24>

<item 25>
Rondanini Pietà
The Rondanini Pietà is a marble sculpture that Michelangelo worked on from 1552 until the last days of his life, in 1564. Several sources indicate that there
were actually three versions, with this one being the last. The name Rondanini refers to the fact that the sculpture stood for centuries in the courtyard at the
Palazzo Rondanini in Rome. Certain sources point out that biographer Giorgio Vasari had referred to this Pietà in 1550, suggesting that the first version may
already have been underway at that time. The work is now in the Museum of Rondanini Pietà of Sforza Castle in Milan.
</item 25>

<item 26>
Flora, Louisiana
Flora is an unincorporated community in Natchitoches Parish, Louisiana, United States. It is located near the intersection of Louisiana highways 120 and 478,
south of Natchitoches.
</item 26>

<item 27>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 27>

<item 28>
Family Rosary Crusade (TV program)
The Family Rosary Crusade is a multi-media based ministry in the Philippines. In the 1950s, Reverend Father Fr. Patrick Peyton, CSC came to the Philippines upon
the invitation of the Dominican Fathers, or Order of Preachers, to conduct and speak on his worldwide efforts to promote the praying of the Family Rosary all
over the world. Father Peyton was warmly welcomed in the Philippines and from thereon, his mission has grown and expanded all over the country. Father Peyton
died in 1992, but his mission in the Philippines continues to date with programs airing in various radio and television networks.
</item 28>

<item 29>
Lorenzo Baraldi
Lorenzo Baraldi studied at the faculty of set design of the "Istituto d'Arte Paolo Toschi" in Parma, Italy, and attended the set decoration classes of the
Accademia di Belle Arti di Brera in Milan. He taught set decoration at the Accademia di Belle Arti in Viterbo from 1993 to 1995, at the "Centro Sperimentale di
Cinematografia" from 1994 to 1995, at the "Accademia di Costume e Moda" in Rome from 1995 to 1998, at the "Associazione Scenografi Costumisti e Arredatori" from
1998 to 1999, at the "Istituto Europeo di Design" (I.E.D.) during the academic year 2005–2006, and in the Campus for arts student of the "Sannio Film Festival"
in the years 2008 and 2009. He made a series of lectures on scenography and scenotechnics at the "Istituto d'Arte Paolo Toschi" in Parma in winter 1996 and in
2000–2001.
</item 29>

<item 30>
Raffaele di Paco
Raffaele di Paco (6 July 1908–21 May 1996) was an Italian road racing cyclist, who won five stages in the 1931 Tour de France four stages in the 1932 Tour de
France and two stages in the 1935 Tour de France, and wore the yellow jersey for a total of four days in 1931. One of these, after stage 5, he shared the lead
with Charles Pélissier. Di Paco was born and died in Fauglia, Tuscany.
</item 30>

<item 31>
Forlanini (district of Milan)
Forlanini is a district ("quartiere") of Milan, Italy. It is part of the Zone 4 administrative division, located east of the city centre.
</item 31>

<item 32>
Vestal Goodman
Vestal Goodman died at the age 74 of complications from influenza while on Christmas vacation in Florida with her family. She died in the ambulance on the way
to the hospital in Celebration, Florida. Her son Rick said it was very appropriate for her death that it would happen in a place called Celebration.
</item 32>

<item 33>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 33>

<item 34>
Jack London
Stasz notes that in his memoirs, Chaney refers to London's mother Flora Wellman as having been his "wife"; he also cites an advertisement in which Flora called
herself "Florence Wellman Chaney".According to Flora Wellman's account, as recorded in the San Francisco Chronicle of June 4, 1875, Chaney demanded that she
have an abortion. When she refused, he disclaimed responsibility for the child. In desperation, she shot herself. She was not seriously wounded, but she was
temporarily deranged. After giving birth, Flora turned the baby over for care to Virginia Prentiss, an African-American woman and former slave. She was a major
maternal figure throughout London's life. Late in 1876, Flora Wellman married John London, a partially disabled Civil War veteran, and brought her baby John,
later known as Jack, to live with the newly married couple. The family moved around the San Francisco Bay Area before settling in Oakland, where London
completed public grade school.
</item 34>

<item 35>
Joe Flexer
In 1963 Flexer moved to Canada settling in Winnipeg, Manitoba where he became involved in the anti-war movement protesting the Vietnam War and participated in
the celebrated removal of Dow Chemical from the U of M campus. In 1968 he moved to Montreal. Following a brief stay in Israel in 1970, where he lived and worked
on kibbutz Gan-Shmuel, he moved back to Canada and settled in Toronto in 1970. There he joined the Waffle, a radical socialist tendency within the New
Democratic Party, becoming its provincial organizer in Ontario. Moving leftward, he helped form the Red Circle, a Marxist tendency within the Waffle. When the
Waffle was forced out of the NDP in 1972, Flexer and the Red Circle split with the Waffle, opposing its decision to leave the NDP, and tried to continue Marxist
activities within the NDP.
</item 35>

<item 36>
Canonization of Pope John XXIII and Pope John Paul II
Pope John XXIII (25 November 1881 – 3 June 1963) and Pope John Paul II (18 May 1920 – 2 April 2005) reigned as popes of the Roman Catholic Church and the
sovereigns of Vatican City (respectively from 1958 to 1963 and 1978 to 2005). Their canonizations were held on 27 April 2014. The decision to canonize was made
official by Pope Francis on 5 July 2013 following the recognition of a miracle attributed to the intercession of John Paul II, while John XXIII was canonized
for his merits of opening the Second Vatican Council. The date of the canonization was assigned on 30 September 2013.
</item 36>

<item 37>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 37>

<item 38>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 38>

<item 39>
Robert Royal (author)
Royal received his BA and MA from Brown University and his PhD from The Catholic University of America. He has taught at Brown University, Rhode Island College,
and The Catholic University of America. From 1980 to 1982 he was editor-in-chief of "Prospect" magazine in Princeton, New Jersey. From 1986 to 1999 he served as
vice president of the Ethics and Public Policy Center, along with president George Weigel from 1989 to 1996.
</item 39>

<item 40>
Edward G. Robinson
After one of his brothers was attacked by an anti-semitic mob, the family decided to immigrate to the United States. Robinson arrived in New York City on
February 21, 1904. "At Ellis Island I was born again", he wrote. "Life for me began when I was 10 years old." He grew up on the Lower East Side, had his Bar
Mitzvah at First Roumanian-American Congregation, and attended Townsend Harris High School and then the City College of New York, planning to become a criminal
attorney. An interest in acting and performing in front of people led to him winning an American Academy of Dramatic Arts scholarship, after which he changed
his name to "Edward G. Robinson" (the G. standing for his original surname).
</item 40>

<item 41>
Julio Terrazas Sandoval
Julio Terrazas Sandoval (March 7, 1936 – December 9, 2015) was a Cardinal Priest and Archbishop Emeritus of the Roman Catholic Archdiocese of Santa Cruz de la
Sierra in the Roman Catholic Church.
</item 41>

<item 42>
Laurean Rugambwa
Laurean Rugambwa (July 12, 1912 – December 8, 1997) was the first modern native African Cardinal of the Roman Catholic Church. He served as Archbishop of Dar es
Salaam from 1968 to 1992, and was elevated to the cardinalate in 1960.
</item 42>

<item 43>
Louis J. Gallagher
Born in Boston, Louis J. Gallagher entered the Society of Jesus on August 15, 1905, and was ordained as a priest in 1920, and worked for a while as the
headmaster of Xavier High School in New York City (1921–22).
</item 43>

<item 44>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 44>

<item 45>
Pope Paul VI
In December 2013, Vatican officials approved a supposed miracle that was attributed to the intercession of the late pontiff which was the curing of an unborn
child in California, U.S.A in the 1990s. It was expected that Pope Francis would approve the miracle in the near future, thus, warranting the beatification of
the late pontiff. In February 2014, it was reported that the consulting Vatican theologians to the Congregation for the Causes of Saints recognized the miracle
attributed to the late pontiff.
</item 45>

<item 46>
Jakob Rem
Jakob Rem (June 1546 - 12 October 1618) was an Austrian member of the Society of Jesus, a Catholic evangelical organization, and an early member of the
Congregation of Marian Fathers. He introduced the phrase "Mater admirablis" into the litany.
</item 46>

<item 47>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 47>

<item 48>
Egidio Vagnozzi
Egidio Vagnozzi (26 February 1906 – 26 December 1980) was an Italian Cardinal of the Catholic Church. He served as the second president of the Prefecture for
the Economic Affairs of the Holy See from 1968 until his death, and was elevated to the cardinalate in 1967.
</item 48>

<item 49>
Giovanni Sgro
Born in Seminara, Italy, Sgro emigrated to Australia in 1952. He was a painter and decorator. He was founding President of FILEF (Federation of Italian Migrant
</item 49>

<item 50>
Radulphe
Radulphe (also spelled Radulph, Rodolphe, etc.) was a French monk who, without permission from his superiors, left his monastery in France and travelled to the
Rhine Valley during the Second Crusade (1147–49) where he preached "that the Jews should be slain as the enemies of the Christian religion."
</item 50>
=== END ITEM id=5c238c2e3c8f9ade ===

=== ITEM id=1b74ddd801622d5c ===
Gold sentences and facts:
Sentence 0: Papa Roach is an American rock band from Vacaville, California, formed in 1993. The original lineup consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
  Fact 0.0: Papa Roach is an American rock band from Vacaville, California.
  Fact 0.1: Papa Roach was formed in 1993.
  Fact 0.2: The original lineup of Papa Roach consisted of lead vocalist Jacoby Shaddix, guitarist Jerry Horton, drummer Dave Buckner, bassist Will James, and trombonist Ben Luther.
Sentence 1: Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation). The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death metal label.
  Fact 1.0: Pathology is an American death metal band from San Diego, California.
  Fact 1.1: Pathology was formed in 2006 by drummer Dave Astor.
  Fact 1.2: Dave Astor was previously with The Locust and Cattle Decapitation.
  Fact 1.3: Pathology was signed to Victory Records for an over three-year period.
  Fact 1.4: Pathology is currently signed to Sevared Records.
  Fact 1.5: Sevared Records is an independent New York-based death metal label.
Sentence 2: The city had a population of 1,307,402 according to the 2010 census, distributed over a land area of 372.1 square miles (963.7 km2). The urban area of San Diego extends beyond the administrative city limits and had a total population of 2,956,746, making it the third-largest urban area in the state, after that of the Los Angeles metropolitan area and San Francisco metropolitan area. They, along with the Riverside–San Bernardino, form those metropolitan areas in California larger than the San Diego metropolitan area, with a total population of 3,095,313 at the 2010 census.
  Fact 2.0: The city of San Diego had a population of 1,307,402 according to the 2010 census.
  Fact 2.1: The city of San Diego covers a land area of 372.1 square miles (963.7 km2).
  Fact 2.2: The urban area of San Diego extends beyond the administrative city limits.
  Fact 2.3: The urban area of San Diego had a total population of 2,956,746.
  Fact 2.4: The urban area of San Diego is the third-largest urban area in the state, after the Los Angeles metropolitan area and the San Francisco metropolitan area.
  Fact 2.5: The Los Angeles and San Francisco metropolitan areas, along with the Riverside-San Bernardino area, form the California metropolitan areas larger than the San Diego metropolitan area.
  Fact 2.6: The San Diego metropolitan area had a total population of 3,095,313 at the 2010 census.
Sentence 3: "Getting Away with Murder" is the first single from the band Papa Roach's third album, "Getting Away with Murder". The song shows the band's new sound, the sound of the song is hard rock instead of their previous nu metal sound. The song also features no rapping at all, something that was used in Papa Roach's previous singles. The video is performance-based, showing the band playing in a Stock Exchange Hall with references filled with fans (including sexual imagery which led the band's lead singer Jacoby Shaddix to describe the video as "stocks and bondage" in an MTV2 interview). It was directed by Motion Theory. The song is also the former theme song for "WWE Tough Enough". It was featured in the 2004 video game "" It was also featured in the video game "MX vs. ATV Unleashed" in 2005. A "clean" remix of the song called "Getting Away With... (Gran Turismo 4 Vrenna/Walsh Remix)" was featured in "Gran Turismo 4"; it was a bit faster, had the heavily distorted guitars toned down, and had a backing whisper of the words "getting away" instead of "..with murder".
  Fact 3.0: Getting Away with Murder is the first single from Papa Roach's third album, also titled Getting Away with Murder.
  Fact 3.1: The song shows the band's new sound.
  Fact 3.2: The sound of the song is hard rock instead of the band's previous nu metal sound.
  Fact 3.3: The song features no rapping at all.
  Fact 3.4: Rapping was used in Papa Roach's previous singles.
  Fact 3.5: The video for the song is performance-based and shows the band playing in a Stock Exchange Hall.
  Fact 3.6: The video for the song has references filled with fans, including sexual imagery.
  Fact 3.7: Lead singer Jacoby Shaddix described the video as stocks and bondage in an MTV2 interview.
  Fact 3.8: The video was directed by Motion Theory.
  Fact 3.9: The song is the former theme song for WWE Tough Enough.
  Fact 3.10: The song was featured in the 2004 video game (title omitted in source).
  Fact 3.11: The song was featured in the video game MX vs. ATV Unleashed in 2005.
  Fact 3.12: A clean remix of the song called Getting Away With... (Gran Turismo 4 Vrenna/Walsh Remix) was featured in Gran Turismo 4.
  Fact 3.13: The Gran Turismo 4 remix was a bit faster than the original.
  Fact 3.14: The Gran Turismo 4 remix had the heavily distorted guitars toned down.
  Fact 3.15: The Gran Turismo 4 remix had a backing whisper of the words getting away instead of ...with murder.

Retrieved items:
<item 1>
Houston
The Baylor College of Medicine has annually been considered within the top ten medical schools in the nation; likewise, the MD Anderson Cancer Center has
consistently ranked as one of the top two U.S. hospitals specializing in cancer care by U.S. News & World Report since 1990. The Menninger Clinic, a renowned
psychiatric treatment center, is affiliated with Baylor College of Medicine and The Methodist Hospital System. With hospital locations nationwide and
headquarters in Houston, the Triumph Healthcare hospital system is the third largest long term acute care provider nationally.
</item 1>

<item 2>
Southern California
Los Angeles (at 3.7 million people) and San Diego (at 1.3 million people), both in southern California, are the two largest cities in all of California (and two
of the eight largest cities in the United States). In southern California there are also twelve cities with more than 200,000 residents and 34 cities over
100,000 in population. Many of southern California's most developed cities lie along or in close proximity to the coast, with the exception of San Bernardino
and Riverside.
</item 2>

<item 3>
Southern California
Southern California consists of a heavily developed urban environment, home to some of the largest urban areas in the state, along with vast areas that have
been left undeveloped. It is the third most populated megalopolis in the United States, after the Great Lakes Megalopolis and the Northeastern megalopolis. Much
of southern California is famous for its large, spread-out, suburban communities and use of automobiles and highways. The dominant areas are Los Angeles, Orange
County, San Diego, and Riverside-San Bernardino, each of which is the center of its respective metropolitan area, composed of numerous smaller cities and
communities. The urban area is also host to an international metropolitan region in the form of San Diego–Tijuana, created by the urban area spilling over into
Baja California.
</item 3>

<item 4>
London
London is home to five major medical schools – Barts and The London School of Medicine and Dentistry (part of Queen Mary), King's College London School of
Medicine (the largest medical school in Europe), Imperial College School of Medicine, UCL Medical School and St George's, University of London – and has a large
number of affiliated teaching hospitals. It is also a major centre for biomedical research, and three of the UK's five academic health science centres are based
in the city – Imperial College Healthcare, King's Health Partners and UCL Partners (the largest such centre in Europe).
</item 4>

<item 5>
New York City
In its 2013 ParkScore ranking, The Trust for Public Land reported that the park system in New York City was the second best park system among the 50 most
populous U.S. cities, behind the park system of Minneapolis. ParkScore ranks urban park systems by a formula that analyzes median park size, park acres as
percent of city area, the percent of city residents within a half-mile of a park, spending of park services per resident, and the number of playgrounds per
10,000 residents.
</item 5>

<item 6>
Medical College of Georgia
The Medical College of Georgia (often referred to as MCG) is the flagship medical school of the University System of Georgia, the state's only public medical
school, and one of the top 10 largest medical schools in the United States. Established in 1828 as the Medical Academy of Georgia, MCG is the oldest and
founding school of Augusta University. It is the third - oldest medical school in the Southeast and the 13th oldest in the nation. With 22 departments, it
offers both a Doctor of Medicine (MD) as well as MD - PhD, MD - MPH, and MD - MBA degrees. Its ranking in research is # 83, and its ranking in primary care is
Not Published.
</item 6>

<item 7>
Southern California
Within southern California are two major cities, Los Angeles and San Diego, as well as three of the country's largest metropolitan areas. With a population of
3,792,621, Los Angeles is the most populous city in California and the second most populous in the United States. To the south and with a population of
1,307,402 is San Diego, the second most populous city in the state and the eighth most populous in the nation.
</item 7>

<item 8>
Getting Away with Murder (web series)
Getting Away with Murder is an American television and web series, which airs on the IFC in the United States.
</item 8>

<item 9>
Pathology (band)
Pathology is an American death metal band from San Diego, California, formed in 2006 by drummer Dave Astor (previously with The Locust and Cattle Decapitation).
The band were signed to Victory Records for an over three-year period, but now are currently signed to Sevared Records, an independent New York-based death
metal label.
</item 9>

<item 10>
Melbourne
Some of Australia's most prominent and well known schools are based in Melbourne. Of the top twenty high schools in Australia according to the Better Education
ranking, six are located in Melbourne. There has also been a rapid increase in the number of International students studying in the city. Furthermore, Melbourne
was ranked the world's fourth top university city in 2008 after London, Boston and Tokyo in a poll commissioned by the Royal Melbourne Institute of Technology.
Melbourne is the home of seven public universities: the University of Melbourne, Monash University, Royal Melbourne Institute of Technology (RMIT University),
Deakin University, La Trobe University, Swinburne University of Technology and Victoria University.
</item 10>
=== END ITEM id=1b74ddd801622d5c ===

=== ITEM id=db8072ef2de9a55a ===
Gold sentences and facts:
Sentence 0: The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
  Fact 0.0: The television industry developed in New York.
  Fact 0.1: The television industry is a significant employer in New York City's economy.
  Fact 0.2: The three major American broadcast networks (ABC, CBS, and NBC) are all headquartered in New York.
  Fact 0.3: Many cable networks are based in New York City.
  Fact 0.4: MTV, Fox News, HBO, Showtime, Bravo, Food Network, AMC, and Comedy Central are based in New York City.
  Fact 0.5: The City of New York operates a public broadcast service, NYCTV.
  Fact 0.6: NYCTV has produced several original Emmy Award-winning shows covering music and culture in city neighborhoods and city government.
Sentence 1: The Cube is an hour-long teleplay that aired on NBC's weekly anthology television show "NBC Experiment in Television" in 1969. The production was produced and directed by puppeteer and filmmaker Jim Henson, and was one of several experiments with the live-action film medium which he conducted in the 1960s, before focusing entirely on "The Muppets" and other puppet works. The screenplay was co-written by long-time Muppet writer Jerry Juhl.
  Fact 1.0: The Cube is an hour-long teleplay.
  Fact 1.1: The Cube aired on NBC's weekly anthology television show 'NBC Experiment in Television' in 1969.
  Fact 1.2: The Cube was produced and directed by puppeteer and filmmaker Jim Henson.
  Fact 1.3: The Cube was one of several experiments with the live-action film medium that Jim Henson conducted in the 1960s.
  Fact 1.4: Jim Henson focused entirely on 'The Muppets' and other puppet works after his 1960s live-action experiments.
  Fact 1.5: The screenplay of The Cube was co-written by long-time Muppet writer Jerry Juhl.
Sentence 2: Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers. The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere on February 7, 2018 and conclude on February 25, 2018.
  Fact 2.0: Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin-off series of the American reality television series Big Brother.
  Fact 2.1: The upcoming season of Celebrity Big Brother will air during the winter of the 2017–18 network television season on CBS.
  Fact 2.2: The upcoming Celebrity Big Brother season will be the second U.S. Big Brother season to air outside the usual summer television season.
  Fact 2.3: The first U.S. Big Brother season to air outside the usual summer television season was Big Brother 9 in 2008.
  Fact 2.4: Julie Chen will return as host of Celebrity Big Brother.
  Fact 2.5: Allison Grodner and Rich Meehan will return as executive producers.
  Fact 2.6: The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America.
  Fact 2.7: CBS announced that the series is set to premiere on February 7, 2018.
  Fact 2.8: CBS announced that the series is set to conclude on February 25, 2018.

Retrieved items:
<item 1>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 1>

<item 2>
Celebrity Big Brother (American TV series)
Celebrity Big Brother also known as Big Brother: Celebrity Edition is a spin - off series of the American reality television series Big Brother. This season
will air during the winter of the 2017 -- 18 network television season on CBS and will be the second U.S. Big Brother season to air outside the usual summer
television season, the first being Big Brother 9 in 2008. Julie Chen will return as host, with Allison Grodner and Rich Meehan returning as executive producers.
The season will be produced by Fly on the Wall Entertainment in association with Endemol Shine North America. CBS announced that the series is set to premiere
on February 7, 2018 and conclude on February 25, 2018.
</item 2>

<item 3>
Big Brother (American TV series)
The series currently has two spin - offs: Big Brother: Over The Top, which was the first reality game show to air exclusively on a streaming platform airing in
Fall 2016 on CBS's streaming service, CBS All Access; and Celebrity Big Brother, set to air on CBS in early 2018.
</item 3>

<item 4>
Big Brother Naija (season 3)
Big Brother Naija 2018, also known as Big Brother Naija: Double Wahala is the third season of the Nigerian version of the reality show Big Brother. It was
launched on 28 January 2018 on DStv channel 198. Ex-housemate Ebuka Obi - Uchendu from season one as the host.
</item 4>

<item 5>
Celebrity Big Brother (American TV series)
Celebrity Big Brother, also known as Big Brother: Celebrity Edition, is a spin - off series of the American reality television series Big Brother. This season
aired during the winter of the 2017 -- 18 network television season on CBS and was the second U.S. Big Brother season to air outside the usual summer television
season, the first being Big Brother 9 in 2008. Julie Chen returned as host, with Allison Grodner and Rich Meehan returning as executive producers. The season
was produced by Fly on the Wall Entertainment in association with Endemol Shine North America. The season premiered on February 7, 2018.
</item 5>

<item 6>
Bigg Boss
Bigg Boss is a Hindi (Bollywood) adaption of Big Brother created in Netherlands by John de Mol Jr., largely based on the Celebrity Big Brother model owned by
the Endemol Shine Group. The show was named Bigg Boss and a house was constructed for the purpose of the show at Lonavla in Maharashtra. Bigg Boss debuted on
television in 2006 through Sony Entertainment Television with Arshad Warsi as the host. The show gained popularity after Shilpa Shetty emerged as the winner in
Celebrity Big Brother 5 (UK) and replaced Warsi as the host in the second season of Bigg Boss. From the second season, the show has moved to Viacom 18's Colors.
</item 6>

<item 7>
The Cube (film)
The Cube is an hour-long teleplay that aired on NBC's weekly anthology television show "NBC Experiment in Television" in 1969. The production was produced and
directed by puppeteer and filmmaker Jim Henson, and was one of several experiments with the live-action film medium which he conducted in the 1960s, before
focusing entirely on "The Muppets" and other puppet works. The screenplay was co-written by long-time Muppet writer Jerry Juhl.
</item 7>

<item 8>
Celebrity Big Brother (American TV series)
The main television coverage of Celebrity Big Brother was screened on CBS during the winter of the 2017 -- 18 network television season. CBS decided to schedule
the spin - off during the February 2018 sweeps period to counterprogram NBC's coverage of the 2018 Winter Olympics. Episodes aired on Sundays, Mondays,
Wednesdays, and Fridays with two special episodes on Thursday, February 8 and Saturday, February 24. All episodes aired for one hour and aired from 8: 00 - 9:
00 p.m. EST; the Friday episodes and the season finale, however, ran for two hours each (from 8: 00 - 10: 00 p.m. EST). The live Internet feeds returned for the
American version of Celebrity Big Brother as part of CBS All Access. Alongside the weekly shows on CBS, the companion series Big Brother: After Dark returned on
Pop under the title Celebrity Big Brother: After Dark. The show provided live coverage nightly from inside the House.
</item 8>

<item 9>
New York City
The television industry developed in New York and is a significant employer in the city's economy. The three major American broadcast networks are all
headquartered in New York: ABC, CBS, and NBC. Many cable networks are based in the city as well, including MTV, Fox News, HBO, Showtime, Bravo, Food Network,
AMC, and Comedy Central. The City of New York operates a public broadcast service, NYCTV, that has produced several original Emmy Award-winning shows covering
music and culture in city neighborhoods and city government.
</item 9>

<item 10>
CBC Television
With the closure of E! and other changes in the media landscape, several former CBC affiliates have since joined City or Global, or closed altogether.
</item 10>
=== END ITEM id=db8072ef2de9a55a ===
