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

=== ITEM id=8840c5f3e094b56d ===
Gold sentences and facts:
Sentence 0: The Earth 's magnetic field serves to deflect most of the solar wind , whose charged particles would otherwise strip away the ozone layer that protects the Earth from harmful ultraviolet radiation . One stripping mechanism is for gas to be caught in bubbles of magnetic field , which are ripped off by solar winds . Calculations of the loss of carbon dioxide from the atmosphere of Mars , resulting from scavenging of ions by the solar wind , indicate that the dissipation of the magnetic field of Mars caused a near total loss of its atmosphere .
  Fact 0.0: The Earth's magnetic field serves to deflect most of the solar wind.
  Fact 0.1: The solar wind's charged particles would otherwise strip away the ozone layer.
  Fact 0.2: The ozone layer protects the Earth from harmful ultraviolet radiation.
  Fact 0.3: One stripping mechanism is for gas to be caught in bubbles of magnetic field.
  Fact 0.4: The bubbles of magnetic field are ripped off by solar winds.
  Fact 0.5: Calculations of the loss of carbon dioxide from the atmosphere of Mars result from scavenging of ions by the solar wind.
  Fact 0.6: The calculations indicate that the dissipation of the magnetic field of Mars caused a near total loss of the atmosphere of Mars.

Retrieved items:
<item 1>
Earth's magnetic field
This buoyancy is enhanced by chemical separation : As the core cools , some of the molten iron solidifies and is plated to the inner core . In the process ,
lighter elements are left behind in the fluid , making it lighter . This is called compositional convection . A Coriolis effect , caused by the overall
planetary rotation , tends to organize the flow into rolls aligned along the north - south polar axis . A dynamo can amplify a magnetic field , but it needs a
`` seed '' field to get it started . For the Earth , this could have been an external magnetic field . Early in its history the Sun went through a T - Tauri
phase in which the solar wind would have had a magnetic field orders of magnitude larger than the present solar wind . However , much of the field may have been
screened out by the Earth 's mantle . An alternative source is currents in the core - mantle boundary driven by chemical reactions or variations in thermal or
electric conductivity . Such effects may still provide a small bias that are part of the boundary conditions for the geodynamo .
</item 1>

<item 2>
Earth's magnetic field
It was compiled from satellite , marine , aeromagnetic and ground magnetic surveys . The latest version , EMM2015 , includes data from The European Space Agency
's Swarm satellite mission . Biomagnetism ( edit ) Main article : Magnetoception Animals including birds and turtles can detect the Earth 's magnetic field ,
and use the field to navigate during migration . Some researchers have found that cows and wild deer tend to align their bodies north - south while relaxing ,
but not when the animals are under high - voltage power lines , suggesting that magnetism is responsible . Other researchers reported in 2011 that they could
not replicate those findings using different Google Earth images . Researchers found out that very weak electromagnetic fields disrupt the magnetic compass used
by European robins and other songbirds to navigate using the Earth 's magnetic field . Neither power lines nor cellphone signals are to blame for the
electromagnetic field effect on the birds , according to the new study published in the 8 May 2014 edition of the journal Nature . Instead , the culprits
consist of frequencies between 2 kHz and 5 MHz , such as AM radio signals and ordinary electronic equipment that might be found in businesses or private homes .
</item 2>

<item 3>
Earth's magnetic field
Magnetosphere ( edit ) An artist 's rendering of the structure of a magnetosphere. 1 ) Bow shock . 2 ) Magnetosheath. 3 ) Magnetopause. 4 ) Magnetosphere. 5 )
Northern tail lobe. 6 ) Southern tail lobe. 7 ) Plasmasphere . Main article : Magnetosphere Earth 's magnetic field , predominantly dipolar at its surface , is
distorted further out by the solar wind . This is a stream of charged particles leaving the Sun 's corona and accelerating to a speed of 200 to 1000 kilometres
per second . They carry with them a magnetic field , the interplanetary magnetic field ( IMF ) . The solar wind exerts a pressure , and if it could reach Earth
's atmosphere it would erode it . However , it is kept away by the pressure of the Earth 's magnetic field . The magnetopause , the area where the pressures
balance , is the boundary of the magnetosphere .
</item 3>

<item 4>
Earth's magnetic field
geology Geodynamics Plate tectonics Geomorphology Water Glaciology Hydrogeology Marine geology Geophysics Geodesy Geomagnetism Geophysical survey Seismology
Tectonophysics Applications Economic geology Engineering geology Planetary geology Geology Earth sciences Geology Geophysics Overview Outline Geophysicists
Subfields Geophysical fluid dynamics Geodesy Geodynamics Geomagnetism Mathematical geophysics Mineral physics Near - surface geophysics Paleomagnetism
Seismology Tectonophysics Physical phenomena Chandler wobble Coriolis effect Earth 's magnetic field Geodynamo Geothermal gradient Gravity of Earth Mantle
convection Precession of the equinoxes Seismic wave Tides Organizations American Geophysical Union American Meteorological Society Canadian Geophysical Union
Environmental and Engineering Geophysical Society European Association of Geoscientists and Engineers European Geosciences Union International Association of
Geomagnetism and Aeronomy International Union of Geodesy and Geophysics Royal Astronomical Society Society of Exploration Geophysicists Seismological Society of
America Magnetospherics Submagnetosphere Atmospheric circulation Aurora Earth 's magnetic field Geosphere Jet stream Polar wind Earth 's magnetosphere Birkeland
current
</item 4>

<item 5>
Earth's magnetic field
Reversals also provide the basis for magnetostratigraphy , a way of dating rocks and sediments . The field also magnetizes the crust , and magnetic anomalies
can be used to search for deposits of metal ores . Humans have used compasses for direction finding since the 11th century A.D. and for navigation since the
12th century . Although the magnetic declination does shift with time , this wandering is slow enough that a simple compass remains useful for navigation .
Using magnetoception various other organisms , ranging from some types of bacteria to pigeons , use the Earth 's magnetic field for orientation and navigation .
Main characteristics ( edit ) Description ( edit ) At any location , the Earth 's magnetic field can be represented by a three - dimensional vector . A typical
procedure for measuring its direction is to use a compass to determine the direction of magnetic North . Its angle relative to true North is the declination ( D
) or variation . Facing magnetic North , the angle the field makes with the horizontal is the inclination ( I ) or magnetic dip . The intensity ( F ) of the
field is proportional to the force it exerts on a magnet .
</item 5>

<item 6>
Earth's magnetic field
Interview with Dr. Dan Lathrop , Geophysicist at the University of Maryland , about his experiments with the Earth 's core and magnetic field . July 3 , 2008
International Geomagnetic Reference Field 2011 Global evolution / anomaly of the Earth 's magnetic field Sweeps are in 10 degree steps at 10 years intervals .
Based on data from : The Institute of Geophysics , ETH Zurich Atmospheric electricity General Geophysics Atmospheric sciences Atmospheric physics Atmospheric
dynamics Atmospheric dynamo Atmospheric chemistry Earth 's magnetic field Electromagnetism ELF / VLF emissions Radio atmospherics Whistlers Chorus Hiss Optical
emissions Transient luminous events Upper - atmospheric lightning Sprites St. Elmo 's fire Ball lightning Sources Solar radiation Lightning Equatorial
electrojet Applications Electrodynamic tethers Magnetotellurics People Georg Wilhelm Richmann Egon Schweidler Nikola Tesla Geology Overviews Outline of geology
Index of geology articles Сomposition and structure Geochemistry Crystallography Mineralogy Petrography Petrology Historical geology Stratigraphy Paleontology
Paleoclimatology Motion Structural geology Geodynamics Plate tectonics Geomorphology Water Glaciology Hydrogeology
</item 6>

<item 7>
Earth's magnetic field
The North geomagnetic pole , located near Greenland in the northern hemisphere , is actually the south pole of the Earth 's magnetic field , and the South
geomagnetic pole is the north pole . The magnetic field is generated by electric currents due to the motion of convection currents of molten iron in the Earth
's outer core driven by heat escaping from the core , a natural process called a geodynamo . While the North and South magnetic poles are usually located near
the geographic poles , they can wander widely over geological time scales , but sufficiently slowly for ordinary compasses to remain useful for navigation .
However , at irregular intervals averaging several hundred thousand years , the Earth 's field reverses and the North and South Magnetic Poles relatively
abruptly switch places . These reversals of the geomagnetic poles leave a record in rocks that are of value to paleomagnetists in calculating geomagnetic fields
in the past . Such information in turn is helpful in studying the motions of continents and ocean floors in the process of plate tectonics . The magnetosphere
is the region above the ionosphere that is defined by the extent of the Earth 's magnetic field in space .
</item 7>

<item 8>
Earth's magnetic field
The nature of Earth 's magnetic field is one of heteroscedastic fluctuation . An instantaneous measurement of it , or several measurements of it across the span
of decades or centuries , are not sufficient to extrapolate an overall trend in the field strength . It has gone up and down in the past for unknown reasons .
Also , noting the local intensity of the dipole field ( or its fluctuation ) is insufficient to characterize Earth 's magnetic field as a whole , as it is not
strictly a dipole field . The dipole component of Earth 's field can diminish even while the total magnetic field remains the same or increases . The Earth 's
magnetic north pole is drifting from northern Canada towards Siberia with a presently accelerating rate -- 10 kilometres ( 6.2 mi ) per year at the beginning of
the 20th century , up to 40 kilometres ( 25 mi ) per year in 2003 , and since then has only accelerated . Physical origin ( edit ) Main article : Dynamo theory
The Earth 's magnetic field is believed to be generated by electric currents in the conductive material of its core , created by convection currents due to heat
escaping from the core .
</item 8>

<item 9>
Earth's magnetic field
The geomagnetic field changes on time scales from milliseconds to millions of years . Shorter time scales mostly arise from currents in the ionosphere (
ionospheric dynamo region ) and magnetosphere , and some changes can be traced to geomagnetic storms or daily variations in currents . Changes over time scales
of a year or more mostly reflect changes in the Earth 's interior , particularly the iron - rich core . Frequently , the Earth 's magnetosphere is hit by solar
flares causing geomagnetic storms , provoking displays of aurorae . The short - term instability of the magnetic field is measured with the K - index . Data
from THEMIS show that the magnetic field , which interacts with the solar wind , is reduced when the magnetic orientation is aligned between Sun and Earth --
opposite to the previous hypothesis . During forthcoming solar storms , this could result in blackouts and disruptions in artificial satellites . Secular
variation ( edit ) Main article : Geomagnetic secular variation Estimated declination contours by year , 1590 to 1990 ( click to see variation ) . Strength of
the axial dipole component of Earth 's magnetic field from 1600 to 2020 .
</item 9>

<item 10>
Earth's magnetic field
Earth 's magnetic field Geosphere Jet stream Polar wind Earth 's magnetosphere Birkeland current Ionosphere Magnetopause Magnetosheath Magnetosphere
Magnetosphere chronology Magnetosphere particle motion Plasmasphere Ring current Van Allen radiation belt Solar wind Coronal cloud Coronal mass ejection Solar
flare Geomagnetic storm Heliosphere Interplanetary magnetic field Heliospheric current sheet Heliopause Space weather Satellites Full list Arase ( 2016 )
Cluster II Double Star Geotail IMAGE MMS ( 2015 ) Polar THEMIS Van Allen Probes WIND Research projects HAARP SHARE Unwin Radar SuperDARN Other magnetospheres
Hermian Lunar Jovian Ganymedian Saturnian Uranian Neptunian Related topics Flux tube Gas torus Lunar swirls Planetary rings Jupiter Saturn Uranus Neptune GND :
4015173 - 6 NDL : 00573127 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Earth%27s_magnetic_field&oldid=819488137 '' Categories : Geomagnetism
Geophysics Magnetospheres Hidden categories : Webarchive template wayback links Good articles Commons category with local link different than on Wikidata
</item 10>

<item 11>
Earth's magnetic field
The two poles wander independently of each other and are not directly opposite each other on the globe . They can migrate rapidly : movements of up to 40
kilometres ( 25 mi ) per year have been observed for the North Magnetic Pole . Over the last 180 years , the North Magnetic Pole has been migrating
northwestward , from Cape Adelaide in the Boothia Peninsula in 1831 to 600 kilometres ( 370 mi ) from Resolute Bay in 2001 . The magnetic equator is the line
where the inclination is zero ( the magnetic field is horizontal ) . The global definition of the Earth 's field is based on a mathematical model . If a line is
drawn through the center of the Earth , parallel to the moment of the best - fitting magnetic dipole , the two positions where it intersects the Earth 's
surface are called the North and South geomagnetic poles . If the Earth 's magnetic field were perfectly dipolar , the geomagnetic poles and magnetic dip poles
would coincide and compasses would point towards them . However , the Earth 's field has a significant non-dipolar contribution , so the poles do not coincide
and compasses do not generally point at either .
</item 11>

<item 12>
Earth's magnetic field
A related phenomenon , a geomagnetic excursion , amounts to an incomplete reversal , with no change in polarity . The Laschamp event is an example of an
excursion , it having occurred during the last ice age ( 41,000 years ago ) . The past magnetic field is recorded mostly by strongly magnetic minerals ,
particularly iron oxides such as magnetite , that can carry a permanent magnetic moment . This remanent magnetization , or remanence , can be acquired in more
than one way . In lava flows , the direction of the field is `` frozen '' in small minerals as they cool , giving rise to a thermoremanent magnetization . In
sediments , the orientation of magnetic particles acquires a slight bias towards the magnetic field as they are deposited on an ocean floor or lake bottom .
This is called detrital remanent magnetization . Thermoremanent magnetization is the main source of the magnetic anomalies around mid-ocean ridges . As the
seafloor spreads , magma wells up from the mantle , cools to form new basaltic crust on both sides of the ridge , and is carried away from it by seafloor
spreading .
</item 12>

<item 13>
Earth's magnetic field
Earth 's magnetic field - wikipedia Earth 's magnetic field Jump to : navigation , search Computer simulation of the Earth 's field in a period of normal
polarity between reversals . The lines represent magnetic field lines , blue when the field points towards the center and yellow when away . The rotation axis
of the Earth is centered and vertical . The dense clusters of lines are within the Earth 's core . Earth 's magnetic field , is also known as the geomagnetic
field , is the magnetic field that extends from the Earth 's interior out into space , where it meets the solar wind , a stream of charged particles emanating
from the Sun . Its magnitude at the Earth 's surface ranges from 25 to 65 microteslas ( 0.25 to 0.65 gauss ) . Roughly speaking it is the field of a magnetic
dipole currently tilted at an angle of about 11 degrees with respect to Earth 's rotational axis , as if there were a bar magnet placed at that angle at the
center of the Earth .
</item 13>

<item 14>
Earth's magnetic field
Currents in the ionosphere and magnetosphere ( edit ) Electric currents induced in the ionosphere generate magnetic fields ( ionospheric dynamo region ) . Such
a field is always generated near where the atmosphere is closest to the Sun , causing daily alterations that can deflect surface magnetic fields by as much as
one degree . Typical daily variations of field strength are about 25 nanoteslas ( nT ) ( one part in 2000 ) , with variations over a few seconds of typically
around 1 nT ( one part in 50,000 ) . Measurement and analysis ( edit ) Detection ( edit ) The Earth 's magnetic field strength was measured by Carl Friedrich
Gauss in 1832 and has been repeatedly measured since then , showing a relative decay of about 10 % over the last 150 years . The Magsat satellite and later
satellites have used 3 - axis vector magnetometers to probe the 3 - D structure of the Earth 's magnetic field . The later Ørsted satellite allowed a comparison
indicating a dynamic geodynamo in action that appears to be giving rise to an alternate pole under the Atlantic Ocean west of S. Africa .
</item 14>

<item 15>
Earth's magnetic field
However the process is complex , and computer models that reproduce some of its features have only been developed in the last few decades . Earth 's core and
the geodynamo ( edit ) A schematic illustrating the relationship between motion of conducting fluid , organized into rolls by the Coriolis force , and the
magnetic field the motion generates . The Earth and most of the planets in the Solar System , as well as the Sun and other stars , all generate magnetic fields
through the motion of electrically conducting fluids . The Earth 's field originates in its core . This is a region of iron alloys extending to about 3400 km (
the radius of the Earth is 6370 km ) . It is divided into a solid inner core , with a radius of 1220 km , and a liquid outer core . The motion of the liquid in
the outer core is driven by heat flow from the inner core , which is about 6,000 K ( 5,730 ° C ; 10,340 ° F ) , to the core - mantle boundary , which is about
3,800 K ( 3,530 ° C ; 6,380 ° F ) .
</item 15>

<item 16>
Earth's magnetic field
The pattern of flow is organized by the rotation of the Earth and the presence of the solid inner core . The mechanism by which the Earth generates a magnetic
field is known as a dynamo . The magnetic field is generated by a feedback loop : current loops generate magnetic fields ( Ampère 's circuital law ) ; a
changing magnetic field generates an electric field ( Faraday 's law ) ; and the electric and magnetic fields exert a force on the charges that are flowing in
currents ( the Lorentz force ) .
</item 16>

<item 17>
Earth's magnetic field
As well as deflecting the solar wind , the Earth 's magnetic field deflects cosmic rays , high - energy charged particles that are mostly from outside the Solar
system . ( Many cosmic rays are kept out of the Solar system by the Sun 's magnetosphere , or heliosphere . ) By contrast , astronauts on the Moon risk exposure
to radiation . Anyone who had been on the Moon 's surface during a particularly violent solar eruption in 2005 would have received a lethal dose . Some of the
charged particles do get into the magnetosphere . These spiral around field lines , bouncing back and forth between the poles several times per second . In
addition , positive ions slowly drift westward and negative ions drift eastward , giving rise to a ring current . This current reduces the magnetic field at the
Earth 's surface . Particles that penetrate the ionosphere and collide with the atoms there give rise to the lights of the aurorae and also emit X-rays . The
varying conditions in the magnetosphere , known as space weather , are largely driven by solar activity .
</item 17>

<item 18>
Earth's magnetic field
Our Magnetic Earth : The Science of Geomagnetism . University of Chicago Press . ISBN 0 - 226 - 52050 - 1 . Merrill , Ronald T. ; McElhinny , Michael W. ;
McFadden , Phillip L. ( 1996 ) . The magnetic field of the earth : paleomagnetism , the core , and the deep mantle . Academic Press . ISBN 978 - 0 - 12 - 491246
- 5 . `` Temperature of the Earth 's core '' . NEWTON Ask a Scientist. 1999 . Tauxe , Lisa ( 1998 ) . Paleomagnetic Principles and Practice . Kluwer . ISBN 0 -
7923 - 5258 - 0 . Towle , J.N. ( 1984 ) . `` The Anomalous Geomagnetic Variation Field and Geoelectric Structure Associated with the Mesa Butte Fault System ,
Arizona '' . Geological Society of America Bulletin . 9 ( 2 ) : 221 -- 225 .
</item 18>

<item 19>
Earth's magnetic field
It extends several tens of thousands of kilometers into space , protecting the Earth from the charged particles of the solar wind and cosmic rays that would
otherwise strip away the upper atmosphere , including the ozone layer that protects the Earth from harmful ultraviolet radiation . Contents ( hide ) 1
Importance 2 Main characteristics 2.1 Description 2.1. 1 Intensity 2.1. 2 Inclination 2.1. 3 Declination 2.2 Geographical variation 2.3 Dipolar approximation
2.4 Magnetic poles 3 Magnetosphere 4 Time dependence 4.1 Short - term variations 4.2 Secular variation 4.3 Magnetic field reversals 4.4 Earliest appearance 4.5
Future 5 Physical origin 5.1 Earth 's core and the geodynamo 5.1. 1 Numerical models 5.2 Currents in the ionosphere and magnetosphere 6 Measurement and analysis
6.1 Detection 6.2 Crustal magnetic anomalies 6.3 Statistical models 6.3. 1 Spherical harmonics 6.3. 1.1 Radial dependence 6.3.
</item 19>

<item 20>
Earth's magnetic field
1.1 Radial dependence 6.3. 2 Global models 7 Biomagnetism 8 See also 9 References 10 Further reading 11 External links Importance ( edit ) The Earth 's magnetic
field serves to deflect most of the solar wind , whose charged particles would otherwise strip away the ozone layer that protects the Earth from harmful
ultraviolet radiation . One stripping mechanism is for gas to be caught in bubbles of magnetic field , which are ripped off by solar winds . Calculations of the
loss of carbon dioxide from the atmosphere of Mars , resulting from scavenging of ions by the solar wind , indicate that the dissipation of the magnetic field
of Mars caused a near total loss of its atmosphere . The study of past magnetic field of the Earth is known as paleomagnetism . The polarity of the Earth 's
magnetic field is recorded in igneous rocks , and reversals of the field are thus detectable as `` stripes '' centered on mid-ocean ridges where the sea floor
is spreading , while the stability of the geomagnetic poles between reversals has allowed paleomagnetists to track the past motion of continents .
</item 20>
=== END ITEM id=8840c5f3e094b56d ===

=== ITEM id=af39e264ff6cf26f ===
Gold sentences and facts:
Sentence 0: Prior to 1940 the term `` jeep '' had been used as U.S. Army slang for new recruits or vehicles , but the World War II `` jeep '' that went into production in 1941 specifically tied the name to this light military 4x4 , arguably making them the oldest four - wheel drive mass - production vehicles now known as SUVs . The Jeep became the primary light 4 - wheel - drive vehicle of the United States Army and the Allies during World War II , as well as the postwar period . The term became common worldwide in the wake of the war . Doug Stewart noted : `` The spartan , cramped , and unstintingly functional jeep became the ubiquitous World War II four - wheeled personification of Yankee ingenuity and cocky , can - do determination . ''
  Fact 0.0: Before 1940, 'jeep' had been used as U.S. Army slang for new recruits or vehicles
  Fact 0.1: The World War II 'jeep' that went into production in 1941 specifically tied the name to a light military 4x4
  Fact 0.2: The World War II jeep arguably made these vehicles the oldest four-wheel drive mass-production vehicles now known as SUVs
  Fact 0.3: The Jeep became the primary light four-wheel-drive vehicle of the United States Army during World War II
  Fact 0.4: The Jeep became the primary light four-wheel-drive vehicle of the Allies during World War II
  Fact 0.5: The Jeep was the primary light four-wheel-drive vehicle of the United States Army and the Allies in the postwar period
  Fact 0.6: The term 'jeep' became common worldwide in the wake of the war
  Fact 0.7: Doug Stewart noted that the spartan, cramped, and unstintingly functional jeep became the ubiquitous World War II four-wheeled personification of Yankee ingenuity and cocky, can-do determination
Sentence 1: At least two Jeep models ( the CJ - 5 and the SJ Wagoneer ) enjoyed extraordinary three - decade production runs of a single body generation . Jeeps have since the war inspired a number of other light utility vehicles , such as the Land Rover . Many Jeep variants serving similar military and civilian roles have since been designed in other nations . In lowercase the term `` jeep '' continues to be used as a generic term for vehicles inspired by the Jeep that are suitable for use on rough terrain .
  Fact 1.0: At least two Jeep models, the CJ-5 and the SJ Wagoneer, enjoyed extraordinary three-decade production runs
  Fact 1.1: The CJ-5 and the SJ Wagoneer each had a production run of a single body generation
  Fact 1.2: Jeeps have inspired a number of other light utility vehicles since the war, such as the Land Rover
  Fact 1.3: Many Jeep variants serving similar military and civilian roles have since been designed in other nations
  Fact 1.4: In lowercase, the term 'jeep' continues to be used as a generic term
  Fact 1.5: The generic term 'jeep' refers to vehicles inspired by the Jeep that are suitable for use on rough terrain
Sentence 2: Jeep 's current product range consists solely of sport utility vehicles and off - road vehicles , but has also included pickup trucks in the past . Some of Jeep 's vehicles , such as the Grand Cherokee and the Wagoneer , reach into the luxury segment . Jeep sold 1.4 million SUVs globally in 2016 , up from 500,000 in 2008 , two - thirds of which in North America , and was Fiat - Chrysler 's best selling brand in the U.S. during the first half of 2017 . In the U.S. alone , over 2400 dealerships hold franchise rights to sell Jeep - branded vehicles , and if Jeep were spun off into a separate company , it is estimated to be worth between $22 and $33.5 billion -- slightly more than all of FCA ( US ) .
  Fact 2.0: Jeep's current product range consists solely of sport utility vehicles and off-road vehicles
  Fact 2.1: Jeep's product range has also included pickup trucks in the past
  Fact 2.2: Some of Jeep's vehicles, such as the Grand Cherokee and the Wagoneer, reach into the luxury segment
  Fact 2.3: Jeep sold 1.4 million SUVs globally in 2016
  Fact 2.4: Jeep sold 500,000 SUVs globally in 2008
  Fact 2.5: Two-thirds of the 1.4 million SUVs Jeep sold globally in 2016 were sold in North America
  Fact 2.6: Jeep was Fiat-Chrysler's best selling brand in the U.S. during the first half of 2017
  Fact 2.7: In the U.S. alone, over 2400 dealerships hold franchise rights to sell Jeep-branded vehicles
  Fact 2.8: If Jeep were spun off into a separate company, it is estimated to be worth between $22 and $33.5 billion
  Fact 2.9: That estimated value is slightly more than all of FCA (US)

Retrieved items:
<item 1>
Jeep
With its solid axles and open top , the Wrangler has been called the Jeep model that is as central to the brand 's identity as the rear - engined 911 is to
Porsche . At least two Jeep models ( the CJ - 5 and the SJ Wagoneer ) enjoyed extraordinary three - decade production runs of a single body generation . Jeeps
have since the war inspired a number of other light utility vehicles , such as the Land Rover . Many Jeep variants serving similar military and civilian roles
have since been designed in other nations . In lowercase the term `` jeep '' continues to be used as a generic term for vehicles inspired by the Jeep that are
suitable for use on rough terrain . Contents ( hide ) 1 World War II Jeeps 1.1 Development -- 1 . Bantam Reconnaissance Car 1.2 Development -- 2 . Enter Willys
and Ford 1.3 Full production -- Willys MB and Ford GPW 2 Post-war military Jeeps 2.1 CJ - V35 / U 2.2 M715 3 Jeep etymology 4 Brand , trademarks and image 4.1
Off - road abilities 5 Company history and ownership 5.
</item 1>

<item 2>
Jeep
5 Main articles : Jeep Cherokee ( XJ ) and Jeep Comanche 1984 -- 2001 XJ Cherokee 1984 -- 1990 XJ Wagoneer 1984 -- 1985 Broughwood 1984 -- 1990 Limited 1986 --
1992 Jeep Comanche ( MJ ) Jeep Wrangler 1989 Jeep Wrangler YJ Islander 1997 Jeep Wrangler TJ 2016 Jeep Wrangler JK Unlimited ( MIAS ' 16 ) Jeep Wrangler Main
article : Jeep Wrangler 1987 -- 1995 Jeep Wrangler YJ 1991 -- 1993 Renegade 1988 -- 1995 Wrangler Long -- Venezuela 1995 Wrangler Rio Grande 1997 -- 2006
Wrangler TJ 2002 TJ Se , X , Sport , Sahara models 2003 TJ Rubicon , Rubicon Tomb Raider Edition , Sahara , Sport , X , Se models , Freedom Edition 2004 -- 2006
TJ Long Wheel Base ( LJ ) Unlimited ( 15 '' Longer than a standard TJ ) Rubicon , Sport , X , Se models 2004 -- 2005 Willys Edition ( 2004 -- 1997 made ,
</item 2>

<item 3>
Jeep
Jeep 's current product range consists solely of sport utility vehicles and off - road vehicles , but has also included pickup trucks in the past . Some of Jeep
's vehicles , such as the Grand Cherokee and the Wagoneer , reach into the luxury segment . Jeep sold 1.4 million SUVs globally in 2016 , up from 500,000 in
2008 , two - thirds of which in North America , and was Fiat - Chrysler 's best selling brand in the U.S. during the first half of 2017 . In the U.S. alone ,
over 2400 dealerships hold franchise rights to sell Jeep - branded vehicles , and if Jeep were spun off into a separate company , it is estimated to be worth
between $22 and $33.5 billion -- slightly more than all of FCA ( US ) . Prior to 1940 the term `` jeep '' had been used as U.S.
</item 3>

<item 4>
Jeep
Also referred to as `` any small plane , helicopter , or gadget . '' This definition is supported by the use of the term `` jeep carrier '' to refer to the Navy
's small escort carriers . Early in 1941 , Willys - Overland demonstrated the vehicle 's off - road capability by having it drive up the steps of the United
States Capitol , driven by Willys test driver Irving `` Red '' Hausmann , who had recently heard soldiers at Fort Holabird calling it a `` jeep . '' When asked
by syndicated columnist Katharine Hillyer for the Washington Daily News ( or by a bystander , according to another account ) what it was called , Hausmann
answered , `` It 's a jeep . '' Katharine Hillyer 's article was published nationally on February 19 , 1941 , and included a picture of the vehicle with the
caption : LAWMAKERS TAKE A RIDE - With Senator Meade , of New York , at the wheel , and Representative Thomas , of New Jersey , sitting beside him , one of the
Army 's new scout cars , known as `` jeeps '' or `` quads '' , climbs up the Capitol steps in a demonstration yesterday .
</item 4>

<item 5>
Jeep
( prototype ) 1963 Jeep XM - 200 : J200 based concept for developing a low - cost vehicle for third - world countries 1965 Jeep / Renault Model H : A light 4x4
prototype based on the Renault 16 1966 FWD Concept Jeepvair : Similar to the Model H but with a Chevrolet Corvair powertrain 1970 XJ001 1970 XJ002 1971 Jeep
Cowboy : A design study using AMC 's `` compact '' automobile platform 1977 Jeep II 1979 Jeep Jeepster II 1986 Cherokee Targa : A two - door Cherokee
convertible ( later revised as Jeep Freedom show car ) 1987 Comanche Thunderchief : This vehicle was put into production later as the Comanche Eliminator 1989
Jeep Concept 1 : Evolved into the ZJ Grand Cherokee 1989 Jeep Rubicon Wrangler : This vehicle was later put in production 1990 Jeep JJ : Essentially what would
later be called the Icon 1990 Jeep Freedom : A revised Cherokee Targa 1991 Jeep Wagoneer 2000 : A large design concept 1993 Jeep Ecco 1997 Jeep Cherokee
Casablanca : A special edition of Cherokee ,
</item 5>

<item 6>
Jeep
windowless hardtop 2014 Jeep Wrangler Level Red 2014 Jeep Cherokee Dakar 2014 Jeep Wrangler MOJO 2015 Jeep Chief 2015 Jeep Wrangler Africa 2015 Jeep Wrangler
Red Rock Responder 2015 Jeep Staff Car : a tribute to Jeep 's military history starting with WWII Current models The Jeep brand currently produces five models ,
but 8 vehicles are under the brand name or use the Jeep logo : Jeep Renegade BU : Subcompact Sport Utility Vehicle Jeep Wrangler JK : Standard wheelbase Compact
Sport utility vehicle , 2 - door version JK Unlimited : Long wheelbase Mid-Size sport utility vehicle , 4 - door version J8 : Mid-Size military sport utility
vehicle ; Produced by AIL , AAV , and AEV . TJL : Compact pickup truck , 2 - door version ; Produced by AAV .
</item 6>

<item 7>
Jeep
Please consider summarizing the material while citing sources as needed . ( December 2017 ) Main article : List of Jeep vehicles Jeep CJ Main article : Jeep CJ
( Civilian Jeep ) 1982 Jeep Scrambler The CJ ( for `` Civilian Jeep '' ) series were literally the first `` Jeep '' branded vehicles produced for the civilian
public , beginning in 1945 with the CJ - 2A , followed by the CJ - 3A in 1949 and the CJ - 3B in 1953 . These early Jeeps are commonly referred to as ``
flatfenders '' because their front fenders were flat and rectangular across , like on their military forebears , the Willys MB and identical Ford GPW models .
The CJ - 4 exists only as a 1951 prototype , and is the `` missing link '' between the flat - fendered CJ - 2A and CJ - 3B and the round - fendered CJ - 5 first
introduced in 1955 .
</item 7>

<item 8>
Jeep
Please consider summarizing the material while citing sources as needed . ( April 2018 ) 1944 CJ - 1 prototype 1949 Alcoa Aluminum - bodied Jeepster Coupe (
prototype ) 1949 / 1950 X-98 prototype ; with flat fenders , but a rounded hood and grille like the CJ - 5 , it may have been the first F - head - powered Jeep
1950 CJ - 4 prototype 1950 CJ - 4 M prototype 1950 CJ - 4 MA prototype 1952 CJ Coiler : experimental design for an all independent suspension , with portal -
hub swing - axles and coil - springs 1958 DJ - 3A Pickup : Prototype pickup truck version of the DJ - 3A 1958 Jeep Creep : prototype utility vehicle ; several
versions built for tests , including a Postal rig and an aircraft tug 1959 Jeep J - 100 Malibu and Berkeley : Later developed into the Wagoneer 1960 Jeep Wide -
Trac : Concept for developing a low - cost vehicle for third - world countries 1962 The Brazilian Jeepster ( prototype ) 1963 Jeep XM - 200 : J200 based concept
for developing a
</item 8>

<item 9>
Jeep
2 - door version ; produced by AEV with the Jeep logo . 2007 -- 2018 Wrangler JK 2007 -- 2009 JK Rubicon , Sahara , X 2010 JK Rubicon , Sahara , Mountain ,
Islander , and Sport Editions 2011 70th Anniversary , Call of Duty : Black Ops , Mojave , and Oscar Mike Military ( 200 made ) Editions 2011 JK - 8 Independence
-- a MOPAR JK pick - up conversion kit , mirroring the 1980s CJ - 8 Scrambler pick - up 2013 Rubicon 10th Anniversary Edition 2013 - 2017 Brute Double Cab :
Pickup truck , 4 - door version , produced by American Expedition Vehicles 2014 Willys Wheeler Edition 2017 -- Jeep Wrangler JL Grand Cherokee Main article :
Jeep Grand Cherokee 1st generation Grand Cherokee ZJ . 2008 - 2010 WK Grand Cherokee .
</item 9>

<item 10>
Jeep
Jeep - wikipedia Jeep Jump to : navigation , search This article is about the U.S. motor manufacturing company . For the original World War II Jeep , see Willys
MB . For other uses , see Jeep ( disambiguation ) . Jeep Type Division Industry Automotive Founded 1943 trademark application 1945 first civilian Jeep launched
Headquarters Toledo , Ohio , U.S. Area served Worldwide Key people Michael Manley ( CEO of Jeep division ) Sergio Marchionne ( CEO of FCA US LLC ) Products
Sport utility vehicles Luxury vehicles Owner Fiat Chrysler Automobiles Parent Willys - Overland ( 1943 - 1953 ) Kaiser - Jeep ( 1953 - 1970 ) American Motors
Corporation ( 1970 - 1986 ) Chrysler ( 1987 - present ) Website jeep.com Jeep is a brand of American automobiles that is a division of FCA US LLC ( formerly
Chrysler Group , LLC ) , a wholly owned subsidiary of Fiat Chrysler Automobiles . Jeep has been a part of Chrysler since 1987 , when Chrysler acquired the Jeep
brand , along with remaining assets , from its previous owner : American Motors Corporation ( AMC ) .
</item 10>
=== END ITEM id=af39e264ff6cf26f ===

=== ITEM id=38e750c3b57fc53b ===
Gold sentences and facts:
Sentence 0: Andy Warhol ( ; born Andrew Warhola; August 6, 1928 – February 22, 1987) was an American artist, director and producer who was a leading figure in the visual art movement known as pop art.
  Fact 0.0: Andy Warhol was born Andrew Warhola.
  Fact 0.1: Andy Warhol's life span runs from August 6, 1928 to February 22, 1987.
  Fact 0.2: Andy Warhol was an American artist.
  Fact 0.3: Andy Warhol was an American director.
  Fact 0.4: Andy Warhol was an American producer.
  Fact 0.5: Andy Warhol was a leading figure in the visual art movement known as pop art.
Sentence 1: Alexander Butler was a British film director who made over sixty features and short films during the 1910s and 1920s including many for G.B. Samuelson's production company.
  Fact 1.0: Alexander Butler was a British film director.
  Fact 1.1: Alexander Butler made over sixty features and short films.
  Fact 1.2: Alexander Butler made those features and short films during the 1910s and 1920s.
  Fact 1.3: Alexander Butler made many of those features and short films for G.B. Samuelson's production company.

Retrieved items:
<item 1>
Herbert Lottman
Herbert Lottman (August 16, 1927, Brooklyn - August 27, 2014, Paris) was an American author who specialized in writing biographies on French subjects.

 An influential biographer, he published 17 biographies, 15 of which were related to French culture, commerce, or politics; including works on Albert Camus,
Colette, Gustave Flaubert, Henri Philippe Pétain, Jules Verne, and the Rothschild banking family of France.

 He wrote that, just before dying, Albert Camus was pledged to marry.

 Camus's estate tried to block his book, partly because of this controversial statement.
</item 1>

<item 2>
Joseph R. Anderson
Joseph Reid Anderson (February 16, 1813 – September 7, 1892) was an American civil engineer, industrialist, and soldier.

 During the American Civil War he served as a Confederate general, and his Tredegar Iron Company was a major source of munitions and ordnance for the
Confederate States Army.

 Starting with a small forge and rolling mill in the mid-1830s, It was a flourishing operation by 1843 when he leased it.

 He eventually bought the company outright in 1848 and forcefully and aggressively built Tredegar Iron Works into the South's largest and most significant iron
works.

 When the Civil War broke out he entered the Army as a Brigadier General in 1861.

 Shortly after he was wounded and then resigned from the Army returning to the iron works.

 It was the Confederacy's major (and for much of the war only) source of cannons and munitions, employing some 900 workers, most of whom slaves.

 His plant was confiscated by the United States In 1865, but returned to him in 1867 and he remained president until his death.

 Anderson was very active in local civic and political affairs.
</item 2>

<item 3>
Hans Aschenborn
Hans Anton Aschenborn (1 February 1888 – 10 April 1931) was a renowned animal painter of African wildlife.

 He worked both in Germany and in southern Africa.

 His work is featured in the older German Thieme-Becker or Saur art encyclopedia.

 A Master of Arts thesis by Karin Skawran concerning the graphic works of Hans Anton Aschenborn was published in the South African art and culture periodical,
"Lantern" in 1965.)

 In 1963 the University of Pretoria published a book about Aschenborn as an artist entitled, "Hans Anton Aschenborn : Mens en Kunstenaar".

 In 1970 another one followed by the Pretoria Art Museum (South Africa).

 Other publications on Aschenborn feature his etchings and linocuts.
</item 3>

<item 4>
Alexander Butler
Alexander Butler was a British film director who made over sixty features and short films during the 1910s and 1920s including many for G.B. Samuelson's
production company.

 Butler directed several British films in Hollywood in 1920, where Samuelson had made an arrangement with Universal Pictures.

 Amongst his notable films are the Sherlock Holmes adaptation "The Valley of Fear" (1916) and the early British horror film "The Beetle" (1919).
</item 4>

<item 5>
Exploding Plastic Inevitable
The Exploding Plastic Inevitable, sometimes simply called Plastic Inevitable or EPI, was a series of multimedia events organized by Andy Warhol between 1966 and
1967, featuring musical performances by The Velvet Underground and Nico, screenings of Warhol's films, and dancing and performances by regulars of Warhol's
Factory, especially Mary Woronov and Gerard Malanga.

 "Andy Warhol's Exploding Plastic Inevitable" is also the title of an 18-minute film by Ronald Nameth with recordings from one week of performances of the shows
which were filmed in Chicago, Illinois, in 1966.

 In December 1966 Warhol included a one-off magazine called "The Plastic Exploding Inevitable" as part of the "Aspen" No. 3 package.
</item 5>

<item 6>
Benedict Arnold
Benedict Arnold (January 14, 1741 [O.S. January 3, 1740] June 14, 1801) was a general during the American Revolutionary War, who fought for the American
Continental Army, and later defected to the British Army.

 While a general on the American side, he obtained command of the fortifications at West Point, New York (which after 1802 would become the site of the U.S.
Military Academy), overlooking the cliffs at the Hudson River (upriver from British-occupied New York City), and planned to surrender them to British forces.

 This plan was exposed in September 1780.

 He was commissioned into the British Army as a brigadier general.
</item 6>

<item 7>
John F. Anderson
John Francis Anderson was an officer in the Union Army during the American Civil War.

 When the war broke out, Anderson who was the son of Maine's former Governor Hugh J. Anderson was initially commissioned First Lieutenant in the militia; and on
September 2, 1861, Anderson became the adjutant of the 24th Regiment Massachusetts Volunteer Infantry.

 He was appointed to Maj. Gen. John G. Foster's staff as a major and an aide-de-camp on June 9, 1863 and served with that officer for most of the remainder of
the war, resigning on March 27, 1865.

 On December 11, 1866, President Andrew Johnson nominated Major Anderson to the honorary grade of brevet brigadier general, to rank from March 13, 1865 and the
United States Senate confirmed the award on February 6, 1867.
</item 7>

<item 8>
Charles Andrew Whitney
Charles Andrew Whitney (November 14, 1864- December 31, 1912) was an American businessman and industrialist in the late 19th century, born in Princeton,
Massachusetts.

 He was part of the prominent American Whitney family.

 In 1859, Charles, his brother Levi L. Whitney, and Orville E. Thompson helped lead the large-scale manufacturing of leather boots and shoes in Chicago and were
attributed with successfully running the first factory of its kind there.

 Whitney himself held patents for the manufacture of leather.
</item 8>

<item 9>
Empire (1964 film)
Empire is a 1964 American black and white silent film written, produced, and directed by Andy Warhol.

 It consists of eight hours and five minutes of continuous slow motion footage of the Empire State Building in New York City.

 Abridged showings of the film were never allowed, and supposedly the unwatchability of the film was an important part of the reason the film was created.

 However, a legitimate Italian VHS produced in association with the Andy Warhol Museum in 2000 contains only an extract of 60 minutes.

 Its use of the long take "in extremis" is an extension of Warhol's earlier work the previous year with "Sleep".

 Warhol employed Rob Trains to be the projectionist for a screening of the film.

 Trains miscalculated and mixed the order and speed of the reels for the eight-hour movie.

 After a positive review in "The New York Times", Warhol actually liked the "mistake" and employed Trains for the entire summer.
</item 9>

<item 10>
Kenneth Anderson (British Army officer)
General Sir Kenneth Arthur Noel Anderson, (25 December 1891 – 29 April 1959) was a senior British Army officer who saw service in both World wars.

 He is mainly remembered as the commander of the British First Army during Operation Torch, the Allied invasion of North Africa.

 He had an outwardly reserved character and did not court popularity either with his superiors or with the public.

 His American superior, General Dwight D. Eisenhower, wrote that he was "blunt, at times to the point of rudeness".

 In consequence he is less well known than many of his contemporaries.

 Richard Mead wrote that "He handled a difficult campaign more competently than his critics suggest, but competence without flair was not good enough for a top
commander in 1944".
</item 10>

<item 11>
What the Butler Saw (play)
What the Butler Saw is a farce written by the English playwright Joe Orton.

 It was premièred at the Queen's Theatre in London on 5 March 1969.

 It was Orton's final play and the second to be performed after his death, following "Funeral Games" in 1968.
</item 11>

<item 12>
Andy Warhol
Andy Warhol ( ; born Andrew Warhola; August 6, 1928 – February 22, 1987) was an American artist, director and producer who was a leading figure in the visual
art movement known as pop art.

 His works explore the relationship between artistic expression, celebrity culture, and advertising that flourished by the 1960s, and span a variety of media,
including painting, silkscreening, photography, film, and sculpture.

 Some of his best known works include the silkscreen paintings "Campbell's Soup Cans" (1962) and "Marilyn Diptych" (1962), the experimental film "Chelsea Girls"
(1966), and the multimedia events known as the "Exploding Plastic Inevitable" (1966–67).
</item 12>

<item 13>
I Shot Andy Warhol
I Shot Andy Warhol is a 1996 American-British independent film about the life of Valerie Solanas and her relationship with the artist Andy Warhol.

 The film marked the debut of Canadian director Mary Harron.

 The film stars Lili Taylor as Valerie, Jared Harris as Andy Warhol, and Martha Plimpton as Valerie's friend Stevie.

 Stephen Dorff plays Warhol superstar Candy Darling.

 John Cale of The Velvet Underground wrote the film's score despite protests from former band member Lou Reed.

 Yo La Tengo plays an anonymous band that is somewhat reminiscent of the group.
</item 13>

<item 14>
Man Will Conquer Space Soon!
Man Will Conquer Space Soon!

 was the title of a famous series of 1950s magazine articles in "Collier's" detailing Wernher von Braun's plans for manned spaceflight.

 Edited by Cornelius Ryan, the individual articles were authored by such space notables of the time as Willy Ley, Fred Lawrence Whipple, Dr. Joseph Kaplan, Dr.
Heinz Haber, and von Braun.

 The articles were illustrated with paintings and drawings by Chesley Bonestell, Fred Freeman, and Rolf Klep, some of the finest magazine illustrators of the
time.
</item 14>

<item 15>
Beautiful Darling
Beautiful Darling: The Life and Times of Candy Darling, Andy Warhol Superstar is a 2010 feature-length documentary film about Candy Darling, the transgender
pioneer, actress and Andy Warhol Superstar.

 The film was written and directed by James Rasin and features Chloë Sevigny as "the voice of Candy Darling", reading from Candy's private diaries and letters.

 Patton Oswalt voices Andy Warhol and Truman Capote.

 Louis Durra composed the score.
</item 15>

<item 16>
John Warhola
John Warhola (May 31, 1925 – December 24, 2010) played a pivotal role in maintaining the legacy of his younger brother, pop artist Andy Warhol, assigned
responsibility by their father on his deathbed to ensure that Andy attended college and serving as a trustee of the Andy Warhol Foundation for the Visual Arts
after his brother's death in 1987.

 Warhola oversaw the establishment of The Andy Warhol Museum in Pittsburgh and the Andy Warhol Museum of Modern Art in Medzilaborce, Slovakia.
</item 16>

<item 17>
Gertrude Vanderbilt Whitney
Gertrude Vanderbilt Whitney (January 9, 1875 – April 18, 1942) was an American sculptor, art patron and collector, and founder in 1931 of the Whitney Museum of
American Art in New York City.

 She was a prominent social figure and hostess, who was born into the wealthy Vanderbilt family and married into the Whitney family.
</item 17>

<item 18>
The Andy Warhol Story
The Andy Warhol Story (1966) is an underground film directed by Andy Warhol with cinematography by Paul Morrissey, and starring Edie Sedgwick and Rene Ricard
(as Andy Warhol).
</item 18>

<item 19>
Green Coca-Cola Bottles
With respect to its artistic merits, Warhol’s painting utilizes repetitive imagery in the shape of hundred and twelve almost identical bottles, evoking a sense
of mechanicalization which overlaps his former usage of mass culture objects.

 The widespread display of advertisement flooded the American public during the sixties, and Warhol had been successful in mapping it onto his canvas, no wonder
it is considered one of Warhol’s masterpieces.
</item 19>

<item 20>
Green Coca-Cola Bottles
Green Coca-Cola Bottles is a 1962 painting by Andy Warhol that depicts numerous Coca-Cola bottles.

 Andy Warhol’s painting “Green Coca-Cola Bottles” attempted to take a mainstream item and converted it into a piece of art.

 Warhol’s piece was a hybrid craft that is to say that he utilized a silkscreen technique, which mechanicalized some aspects of the painting, but also kept it
so that he had to put in some of his individualized “unevenness” across the painting, to reel in the human aspect.

 The painting engenders an optimistic message for the American public, which is best described in Warhol’s own words, “What’s grand about this country is that
America started the tradition where the richest consumers buy essentially the same thing as the poorest... you can know that the President drinks Coke, Liz
Taylor drinks Coke, and, just think, you can drink Coke, too.

 A Coke is a Coke, and no amount of money can get you a better Coke.”

 Here Warhol goes to show that the democratic equality, which allowed the birth of a uniformly governed consumerist mindset, has given them an equal satiating
medium.
</item 20>
=== END ITEM id=38e750c3b57fc53b ===

=== ITEM id=936244b94b9e0dbe ===
Gold sentences and facts:
Sentence 0: Hänt Extra is a Swedish language weekly celebrity and youth magazine published by Aller Media in Stockholm, Sweden.
  Fact 0.0: Hänt Extra is a Swedish language magazine.
  Fact 0.1: Hänt Extra is a weekly magazine.
  Fact 0.2: Hänt Extra is a celebrity and youth magazine.
  Fact 0.3: Hänt Extra is published by Aller Media.
  Fact 0.4: Hänt Extra is published in Stockholm, Sweden.
Sentence 1: Tea Moderna (Macedonian: Теа Модерна ) is a Macedonian woman's weekly magazine women.
  Fact 1.0: Tea Moderna is a Macedonian woman's weekly magazine.
  Fact 1.1: Tea Moderna's name in Macedonian is Теа Модерна.
  Fact 1.2: Tea Moderna is a magazine for women.

Retrieved items:
<item 1>
Hänt Extra
Hänt Extra is a Swedish language weekly celebrity and youth magazine published by Aller Media in Stockholm, Sweden.
</item 1>

<item 2>
Cult MTL
Cult MTL is an English language arts, culture and news website and monthly print publication, based in Montreal, Quebec, Canada.

 Its first print edition appeared on 7 September 2012.

 It was created only a few months after Montreal's last English-language alternative weekly, "Montreal Mirror", was unceremoniously closed by its parent
company, Quebecor.

 The founding editor's of "Cult MTL" were also involved with the "Mirror".

 In August 2013 the print version of the magazine was started.
</item 2>

<item 3>
Albanians in the Republic of Macedonia
Albanians are the largest ethnic minority in the Republic of Macedonia.

 Of the 2,022,547 citizens of Macedonia, 509,083, or 25.2%, are Albanian according to the latest national census in 2002.

 The Albanian minority lives mostly in the north-western part of the country.

 The largest Albanian communities are in the municipalities of Tetovo (70.3% of the total population), Gostivar (66.7%), Debar (58.1%), Struga (56.8%), Kičevo
(54.5%), Kumanovo (25.8%) and Skopje (20.4%).
</item 3>

<item 4>
Spettekaka
Spettekaka or spettkaka ("spiddekaga" in native Scanian) is a local dessert of the southern parts of Sweden, chiefly in the province of Scania (Skåne) but also
in Halland.

 It is an important part of the Scanian culinary heritage.

 The name means "cake on a spit", and this describes the method of preparation: it is the Swedish variation on the spit cake.
</item 4>

<item 5>
Hänt Bild
Hänt Bild is a celebrity magazine published in Sweden.

 The magazine was started in 2003.

 It is part of Aller Media AB.

 It is published on a weekly basis.
</item 5>

<item 6>
Den Za Nas
Den Za Nas (in Macedonian: Ден за нас ) is the title of the fourth Macedonian language album by the Macedonian superstar Toše Proeski released in 2004.

 It is a 2-CD set which contains all of the songs performed on the National final in order to select a song for the Eurovision Song Contest 2004 with which
Proeski would represent Macedonia in the contest.

 The winning song was "Life" which qualified for the final and finished on the 14th place in the final.

 Some extra songs such as "Dzvezdo Severnice", "Me Sakaš So Zborovi", "Ima Li Den Za Nas" and others were recorded especially for the album.
</item 6>

<item 7>
Albanian Coalition &quot;Perspective&quot;
The Albanian Coalition "Perspective" is an Albanian political party in Montenegro.
</item 7>

<item 8>
Katarina Ivanovska
Katarina Ivanovska (Macedonian: Катарина Ивановска ; born 18 August 1988) is a Macedonian model and actress.

 She began her modeling career in 2004, appearing at Milan Fashion Week after winning the Look Models International model search in Macedonia.

 In December, 2004, she appeared in a pictorial for "Elle" magazine and has also appeared in "Citizen K", "Stiletto" and the Italian and Russian "Vogue".

 She has been featured on the covers of "Diva" and "Maxima" magazines and in advertisements for D&G in 2006.

 She is considered the most successful Macedonian model.

 In 2010, Ivanovska appeared in Serbian "Elle" magazine.

 In 2011 she signed a contract for advertising Victoria's Secret products.

 In 2011 she got her first acting job in the Macedonian World War II film, "The Third Half", landing the lead role of a young Jewish girl named Rebecca.
</item 8>

<item 9>
Nikola Mladenov
Nikola Mladenov (Macedonian: Никола Младенов ; 10 March 1964 – 26 March 2013) was a Macedonian journalist, actor, founder and managing editor of the weekly
newspaper "Fokus", widely regarded as one of the most reputable journalists in Macedonia, who along with his colleagues from the newspaper "Mlad borec" is
considered to have laid the basis for the pluralistic principles in the Macedonian journalism.

 The "Award for best research story of the year – Nikola Mladenov", which is awarded by the Macedonian Institute for Media, is named after him.
</item 9>

<item 10>
Hekmat
Hekmat (Persian: حكمت‎ ‎  –"Wisdom") was the first Persian-language newspaper to be published in Egypt, as well as the first Persian journal to be published in
an Arab country.

 Founded and managed by the Iranian expat Mohammad-Mahdi Tabrizi (died 1914), a physician by profession, it was published from 20 September 1892 until 30 May
1911.

 "Hekmat" carried mostly news, but also feature a variety of articles on political and social issues.

 Despite being published in an "Arab country", it avoided the usage of Arabic terms and compoun words as well as Arabicized forms of non-Arab words throughouts
its texts.
</item 10>

<item 11>
Makedonsko Sonce
Makedonsko Sonce (Macedonian: ; English: Macedonian Sun ) is a weekly magazine published in the Republic of Macedonia.

 The title means "Macedonian Sun", referring to the Vergina Sun, which is used in the logo of the magazine.

 It was established by Gjorgija (George) Atanasoski and the first edition was published on June 24, 1994.

 It describes its own political stance as affirming "Macedonian national values, not only on territory of Macedonia but also in the other parts of ethnic
Macedonia".
</item 11>

<item 12>
Football Weekly
Football Weekly is a podcast about football, hosted by "The Guardian" newspaper in the United Kingdom.

 Originally provided weekly (as its name suggests), its popularity led to a mid-weekly spinoff, "Football Weekly Extra".

 "Football Weekly" airs on Mondays during the European football season, after the weekend's fixtures, while "Football Weekly Extra" airs on Thursdays.

 During the Euro 2008, World Cup 2010, Euro 2012, World Cup 2014 and Euro 2016 tournaments the podcast aired daily.
</item 12>

<item 13>
Darza
Darza (Albanian: "Darzë" , Montenegrin and ) is a village in the Ulcinj Municipality, southeastern Montenegro.

 It is a multi-ethnic settlement, inhabited by Montenegrins, Serbs and Albanians.

 According to the 2003 census, the total population was 119.
</item 13>

<item 14>
Minority languages of Montenegro
European Charter for Regional or Minority Languages entered into force in Montenegro in June 2006, following the independence of Montenegro from the State Union
of Serbia and Montenegro on 3 June 2006.

 Constitution of Montenegro from 2007 states that Montenegrin language is official language of country, while Bosnian, Croatian, Serbian and Albanian are
languages in official use.

 The Constitution states that languages in official use are those of groups that form at least 1% of the population of Montenegro, as per 2003 population
census.

 The Law on National Minorities specifies that the percentage of members of national minorities in total population of the local government should be 15% in
order for their language and script to be introduced in official use.

 Media whose founder is Montenegro government are obliged to broadcast news, cultural, educational, sports and entertainment programs in minority languages.

 Minorities and their members have the right to education in their language in regular and vocational education.
</item 14>

<item 15>
Pravda Pyat
Pravda Pyat (Russian: правда пять or "Truth Five") is a weekly Russian tabloid news publication that was a spin-off from "Pravda".

 It was founded by Greek entrepreneurs Christos Giannikos and Fyodoros Giannikos of Pravda International in 1996.

 The magazine replaced "Pravda" when that publication ceased operations.

 Its intended audience was younger readers, and coverage was more sensationalistic than "Pravda", focusing on crime and scandals.
</item 15>

<item 16>
2015 Macedonian Football Supercup
The 2015 Macedonian Supercup was the 3rd Macedonian Football Supercup, an annual Macedonian football match played between the winners of the previous season's
First League and Macedonian Cup.

 The game will be played between Rabotnički, who beat Teteks to win the 2015 Macedonian Cup Final, and Vardar, champions of the 2014–15 First League.

 It was played at Philip II Arena, Skopje and was won by Vardar by 4–3 on penalties after the match was ended 1–1 after the regular and extra time.
</item 16>

<item 17>
Micom Film and TV Productions
It was a family based company with long tradition in show and entertainment business.

 Micom produced around 30.000 minutes of program for National TV Slovenia and other media.

 In 2002 company stopped producing because of the tragedy in the family.

 Both sons went separate way and build their own Film and TV production house.
</item 17>

<item 18>
Tea Moderna (magazine)
Tea Moderna (Macedonian: Теа Модерна ) is a Macedonian woman's weekly magazine women.
</item 18>

<item 19>
Micom Film and TV Productions
MICOM Film and TV Productions was established in 1989 by Sreco Mihelcic in a Former Yugoslavian republic Slovenia.

 In the early 90' company joined two sons, Matjaz Mihelcic - Program director, Producer and Vasja Mihelcic - technical director and Executive Producer.

 MICOM was in 1990s the leading Slovenian creative house, producing TV shows for youth, popular entertainment TV shows and discovered many new TV concepts.

 Micom discovered many talents, different creative people and gave them possibility to express themselves.

 The most popular TV shows were: Lahkih nog naokrog (educational youth TV series), Cari zacimb (entertaining cooking TV series), Razpoke v casu (fantasy TV
series).

 They also produced documentary movies.

 One of them got in 1996 internationally release - Fight for the river and it's distributed by International Historic Films.

.

 In the beginning of 2000 company joined Marjana Mihelcic.

 It was a family based company with long tradition in show and entertainment business.
</item 19>

<item 20>
Alt for Damerne
ALT for Damerne (meaning "All for the Ladies" in English) is a Danish language weekly women's magazine published in Copenhagen, Denmark.
</item 20>
=== END ITEM id=936244b94b9e0dbe ===
