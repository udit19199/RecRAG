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

=== ITEM id=25d2b2ec82c183c3 ===
Gold sentences and facts:
Sentence 0: Tre straniere a Roma, also known as "Three Strangers in Rome", is a 1958 Italian romantic comedy film directed by Claudio Gora starring Claudia Cardinale. The film was one of the very first movies with Claudia Cardinale in a leading role.
  Fact 0.0: Tre straniere a Roma, also known as 'Three Strangers in Rome', is a 1958 Italian romantic comedy film.
  Fact 0.1: Tre straniere a Roma was directed by Claudio Gora.
  Fact 0.2: Tre straniere a Roma stars Claudia Cardinale.
  Fact 0.3: Tre straniere a Roma was one of the very first movies with Claudia Cardinale in a leading role.
Sentence 1: Claudia Cardinale was born Claude Joséphine Rose Cardinale in La Goulette, a neighborhood of Tunis, French protectorate of Tunisia, on 15 April 1938. Her mother, Yolande Greco, was born in Tunisia to Sicilian emigrants from Trapani. Her maternal grandparents had a small shipbuilding firm in Trapani, but later settled in La Goulette, where a large Italian community existed. Her father, Francesco Cardinale, was a railway worker, born in Gela, Sicily. Her native languages were French, Tunisian Arabic, and the Sicilian language of her parents. She did not learn to speak Italian until she had already begun to be cast for Italian films.
  Fact 1.0: Claudia Cardinale was born Claude Joséphine Rose Cardinale.
  Fact 1.1: Claudia Cardinale was born in La Goulette, a neighborhood of Tunis, French protectorate of Tunisia.
  Fact 1.2: Claudia Cardinale was born on 15 April 1938.
  Fact 1.3: Claudia Cardinale's mother, Yolande Greco, was born in Tunisia.
  Fact 1.4: Yolande Greco was born to Sicilian emigrants from Trapani.
  Fact 1.5: Claudia Cardinale's maternal grandparents had a small shipbuilding firm in Trapani.
  Fact 1.6: Claudia Cardinale's maternal grandparents later settled in La Goulette, where a large Italian community existed.
  Fact 1.7: Claudia Cardinale's father, Francesco Cardinale, was a railway worker.
  Fact 1.8: Francesco Cardinale was born in Gela, Sicily.
  Fact 1.9: Claudia Cardinale's native languages were French, Tunisian Arabic, and the Sicilian language of her parents.
  Fact 1.10: Claudia Cardinale did not learn to speak Italian until she had already begun to be cast for Italian films.

Retrieved items:
<item 1>
Seven Slaves Against the World
Seven Slaves Against the World (Italian: "Gli schiavi più forti del mondo"; also known as Seven Slaves Against Rome) is a 1964 Italian sword-and-sandal
adventure film, directed by Michele Lupo, produced by Elio Scardamaglia, written by Lupo and Roberto Gianviti and starring Roger Browne, Gordon Mitchell and
Arnaldo Fabrizio. First released in Italy in 1964, it premiered in New York City, United States on August 18, 1965.
</item 1>

<item 2>
Karl Urban
Karl - Heinz Urban (born 7 June 1972) is a New Zealand actor. He has played Julius Caesar and Cupid in Xena: Warrior Princess and Hercules: The Legendary
Journeys, Éomer in the second and third installments of Peter Jackson's The Lord of the Rings trilogy, Munder in Ghost Ship, Kirill in The Bourne Supremacy,
Black Hat in Priest, John Grimm in Doom, William Cooper in Red, Gavin in Pete's Dragon, Vincent in The Loft, Vaako in the second and third installments of the
Riddick film series, Dr. Leonard ``Bones ''McCoy in Star Trek, Star Trek Into Darkness and Star Trek Beyond, and Judge Dredd in Dredd. He won acclaim for his
performances in New Zealand films The Price of Milk and Out of the Blue. He also played the main character John Kennex in the short - lived television series
Almost Human. He plays Skurge in the 2017 Marvel Studios film Thor: Ragnarok.
</item 2>

<item 3>
Three Strangers in Rome
Tre straniere a Roma, also known as "Three Strangers in Rome", is a 1958 Italian romantic comedy film directed by Claudio Gora starring Claudia Cardinale. The
film was one of the very first movies with Claudia Cardinale in a leading role.
</item 3>

<item 4>
Trevi Fountain
The Trevi Fountain () is a fountain in the Trevi district in Rome, Italy, designed by Italian architect Nicola Salvi and completed by Giuseppe Pannini and
several others. Standing high and wide, it is the largest Baroque fountain in the city and the most famous fountain in the world. The fountain has appeared in
several notable films, including "Roman Holiday", Federico Fellini's "La Dolce Vita", the eponymous "Three Coins in the Fountain", "The Lizzie McGuire Movie",
and "Sabrina Goes to Rome".
</item 4>

<item 5>
Three Coins in the Fountain (film)
Upon its theatrical release, the film received generally positive reviews, particularly for its color and CinemaScope wide - screen cinematography of Italian
filming locations. In his review in The New York Times, Bosley Crowther wrote, ``Three Coins in the Fountain is quite clearly a film in which the locale comes
first. However, the nonsense of its fable tumbles nicely within the picture frame. ''Crowther underscored the film's visual appeal to the audiences of his time.
</item 5>

<item 6>
Perfect Strangers (TV series)
The start of season 3 in fall 1987 found Larry and Balki in a new, larger apartment where Balki had his own room instead of sleeping on a fold - out sofa.
External shots clearly depict a new apartment building. According to season 6, episode 13, Larry and Balki's address is 711 Coldwell Street, Apt # 209, Chicago,
Illinois. The characters never made reference to the move, and Jennifer and Mary Anne were still co-tenants in the new surroundings.
</item 6>

<item 7>
Graph query row:
person: Claudia Cardinale
city: La Goulette
work: None
relationship: None
</item 7>

<item 8>
Strange Planet
Strange Planet is a 1999 Australian comedy directed by Emma-Kate Croghan and starring Claudia Karvan. It was Croghan's follow up to "Love and Other
Catastrophes" and used many of the same cast and crew.
</item 8>

<item 9>
Will Our Heroes Be Able to Find Their Friend Who Has Mysteriously Disappeared in Africa?
Riusciranno i nostri eroi a ritrovare l'amico misteriosamente scomparso in Africa?, internationally released as Will Our Heroes Be Able to Find Their Friend Who
Has Mysteriously Disappeared in Africa?, is a 1968 Italian comedy film directed by Ettore Scola. Production of the film started in 1965, with the working title
"Mister Sabatini, suppongo" ("Mister Sabatini, I suppose"). It inaugurated in Italy a brief vogue of kilometric titles.
</item 9>

<item 10>
Jason and the Argonauts (1963 film)
Men from all over Greece compete for the honor. Because their ship is named the Argo after her builder, Argus (Laurence Naismith), the crew are dubbed the
Argonauts. Among them are Hercules (Nigel Green), Hylas (John Cairney), and Acastus (Gary Raymond), the son of Pelias, sent by his father to sabotage the
voyage.
</item 10>
=== END ITEM id=25d2b2ec82c183c3 ===

=== ITEM id=af84477e18ee378e ===
Gold sentences and facts:
Sentence 0: Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of scientific works of the Hellenistic Era.
  Fact 0.0: Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun.
  Fact 0.1: Heliocentrism places the Sun at the center of the Solar System.
  Fact 0.2: Historically, heliocentrism was opposed to geocentrism.
  Fact 0.3: Geocentrism placed the Earth at the center.
  Fact 0.4: The notion that the Earth revolves around the Sun was proposed as early as the 3rd century BC by Aristarchus of Samos.
  Fact 0.5: At least in the medieval world, Aristarchus's heliocentrism attracted little attention.
  Fact 0.6: The little attention may have been because of the loss of scientific works of the Hellenistic Era.
Sentence 1: Solgränd (Swedish: "Sun Alley") is an alley in Gamla stan, the old town of Stockholm, Sweden. It connects the Stortorget square to the street Prästgatan. It is a parallel street to Storkyrkobrinken, Ankargränd, Spektens gränd, and Kåkbrinken.
  Fact 1.0: Solgränd (Swedish: "Sun Alley") is an alley in Gamla stan, the old town of Stockholm, Sweden.
  Fact 1.1: Solgränd connects the Stortorget square to the street Prästgatan.
  Fact 1.2: Solgränd is a parallel street to Storkyrkobrinken, Ankargränd, Spektens gränd, and Kåkbrinken.

Retrieved items:
<item 1>
Heliocentrism
Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was
opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC
by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of
scientific works of the Hellenistic Era.
</item 1>

<item 2>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 2>

<item 3>
Mikael Persbrandt
Mikael Åke Persbrandt (born 25 September 1963) is a Swedish actor. In Swedish films he is perhaps best known for playing Gunvald Larsson in the Beck series of
movies. He is internationally known for his starring role in the Academy Award winning feature, In a Better World, directed by Susanne Bier. His performance
earned him a 2011 European Film Award nomination for Best Actor. Other parts include the role of Carl Hamilton from the novels by Jan Guillou, as well as Beorn
in The Hobbit.
</item 3>

<item 4>
Mantell Screes
The Mantell Screes () are a rock spur rising to about and bounded by screes (taluses), located northwest of Arkell Cirque on the north side of the Read
Mountains, Shackleton Range, Antarctica. The feature was photographed from the air by the U.S. Navy, 1967, and surveyed by the British Antarctic Survey,
1968–71. In association with the names of geologists grouped in this area, it was named by the UK Antarctic Place-Names Committee in 1971 after English surgeon
and geologist Gideon A. Mantell, known for his discovery of the iguanodon and three other fossil reptiles.
</item 4>

<item 5>
Grimaldo Canella
Grimaldo Canella (d. c. 1184) was the youngest son of Otto Canella and Consul of Genoa in 1162, 1170, and 1184. He later served as an ambassador to the Holy
Roman Empire of Frederick Barbarossa.
</item 5>

<item 6>
Callisto (moon)
Formerly proposed for a launch in 2020, the Europa Jupiter System Mission (EJSM) was a joint NASA/ESA proposal for exploration of Jupiter's moons. In February
2009 it was announced that ESA/NASA had given this mission priority ahead of the Titan Saturn System Mission. ESA's contribution still faced funding competition
from other ESA projects. EJSM consisted of the NASA-led Jupiter Europa Orbiter, the ESA-led Jupiter Ganymede Orbiter, and possibly a JAXA-led Jupiter
Magnetospheric Orbiter.
</item 6>

<item 7>
Kappa Fornacis
In terms of an object on the celestial sphere, Kappa Fornacis is a fifth magnitude star that lies close to the border between the northerly border of Fornax
with Cetus. At magnitude 5.2, it is approximately the seventh-brightest star in the constellation.
</item 7>

<item 8>
Galactic year
The galactic year, also known as a cosmic year, is the duration of time required for the Sun to orbit once around the center of the Milky Way Galaxy. Estimates
of the length of one orbit range from 225 to 250 million terrestrial years. The Solar System is traveling at an average speed of 828,000 km / h (230 km / s) or
514,000 mph (143 mi / s) within its trajectory around the galactic center, a speed at which an object could circumnavigate the Earth's equator in 2 minutes and
54 seconds; that speed corresponds to approximately one 1300th of the speed of light.
</item 8>

<item 9>
Force
What we now call gravity was not identified as a universal force until the work of Isaac Newton. Before Newton, the tendency for objects to fall towards the
Earth was not understood to be related to the motions of celestial objects. Galileo was instrumental in describing the characteristics of falling objects by
determining that the acceleration of every object in free-fall was constant and independent of the mass of the object. Today, this acceleration due to gravity
towards the surface of the Earth is usually designated as  and has a magnitude of about 9.81 meters per second squared (this measurement is taken from sea level
and may vary depending on location), and points toward the center of the Earth. This observation means that the force of gravity on an object at the Earth's
surface is directly proportional to the object's mass. Thus an object that has a mass of  will experience a force:
</item 9>

<item 10>
Icaria Planum
Icaria Planum is a region on Mars in the Thaumasia quadrangle of Mars that is 566.59 km across and is located at 43.27 S and
</item 10>

<item 11>
Solar energy
In the last two decades, photovoltaics (PV), also known as solar PV, has evolved from a pure niche market of small scale applications towards becoming a
mainstream electricity source. A solar cell is a device that converts light directly into electricity using the photoelectric effect. The first solar cell was
constructed by Charles Fritts in the 1880s. In 1931 a German engineer, Dr Bruno Lange, developed a photo cell using silver selenide in place of copper oxide.
Although the prototype selenium cells converted less than 1% of incident light into electricity, both Ernst Werner von Siemens and James Clerk Maxwell
recognized the importance of this discovery. Following the work of Russell Ohl in the 1940s, researchers Gerald Pearson, Calvin Fuller and Daryl Chapin created
the crystalline silicon solar cell in 1954. These early solar cells cost 286 USD/watt and reached efficiencies of 4.5–6%. By 2012 available efficiencies exceed
20% and the maximum efficiency of research photovoltaics is over 40%.
</item 11>

<item 12>
Equinox
The equinoxes, along with solstices, are directly related to the seasons of the year. In the northern hemisphere, the vernal equinox (March) conventionally
marks the beginning of spring in most cultures and is considered the start of the New Year in Hindu calendar and the Persian calendar or Iranian calendars as
Nowruz (means new day), while the autumnal equinox (September) marks the beginning of autumn.
</item 12>

<item 13>
Mission Nuestra Señora de la Soledad
Mission Nuestra Señora de la Soledad, known colloquially as the Soledad Mission or Mission Soledad, is a Spanish mission located near the present - day town of
Soledad, California. The mission was founded by the Franciscan order on October 9, 1791 to convert the Native Americans living in the area to Catholicism. It
was the thirteenth of California's Spanish missions, and is named for Mary, Our Lady of Solitude. The town of Soledad is named for the mission.
</item 13>

<item 14>
The Sun (United Kingdom)
The Sun has been openly antagonistic towards other European nations, particularly the French and Germans. During the 1980s and 1990s, the nationalities were
routinely described in copy and headlines as "frogs", "krauts" or "hun". As the paper is opposed to the EU it has referred to foreign leaders who it deemed
hostile to the UK in unflattering terms. Former President Jacques Chirac of France, for instance, was branded "le Worm". An unflattering picture of German
chancellor Angela Merkel, taken from the rear, bore the headline "I'm Big in the Bumdestag" (17 April 2006).
</item 14>

<item 15>
Mars 6
Mars 6 was launched by a Proton-K carrier rocket with a Blok D upper stage, flying from Baikonur Cosmodrome Site 81/23. The launch occurred at 17:45:48 UTC on 5
August 1973, with the first three stages placing the spacecraft and upper stage into a low Earth parking orbit before the Blok D fired to propel Mars 6 into
heliocentric orbit bound for Mars. The spacecraft performed a course correction on 13 August 1973.
</item 15>

<item 16>
Hydrogen
Throughout the universe, hydrogen is mostly found in the atomic and plasma states whose properties are quite different from molecular hydrogen. As a plasma,
hydrogen's electron and proton are not bound together, resulting in very high electrical conductivity and high emissivity (producing the light from the Sun and
other stars). The charged particles are highly influenced by magnetic and electric fields. For example, in the solar wind they interact with the Earth's
magnetosphere giving rise to Birkeland currents and the aurora. Hydrogen is found in the neutral atomic state in the interstellar medium. The large amount of
neutral hydrogen found in the damped Lyman-alpha systems is thought to dominate the cosmological baryonic density of the Universe up to redshift z=4.
</item 16>

<item 17>
Neptune
An alternative concept is that they formed closer to the Sun, where the matter density was higher, and then subsequently migrated to their current orbits after
the removal of the gaseous protoplanetary disc. This hypothesis of migration after formation is favoured, due to its ability to better explain the occupancy of
the populations of small objects observed in the trans-Neptunian region. The current most widely accepted explanation of the details of this hypothesis is known
as the Nice model, which explores the effect of a migrating Neptune and the other giant planets on the structure of the Kuiper belt.
</item 17>

<item 18>
NGC 210
NGC 210 is a barred spiral galaxy located roughly 67 million light-years from the Solar System in the constellation Cetus. It was discovered on October 3, 1785
by William Herschel and later added to the New General Catalogue.
</item 18>

<item 19>
Cosmo's Cosmic Adventure
Cosmo's Cosmic Adventure: Forbidden Planet is a video game programmed by Todd Replogle and published by Apogee Software. It is a two-dimensional side-scrolling
platform game. Its working titles were "The Adventures of Zonk" and "Cosmo Kid from Space", but Stephen Hornback ultimately gave it the final name. The game was
released in mid March 1992 on the DOS platform.
</item 19>

<item 20>
Arsia Mons
Arsia Mons is the southernmost of three volcanos (collectively known as Tharsis Montes) on the Tharsis bulge near the equator of the planet Mars. To its north
is Pavonis Mons, and north of that is Ascraeus Mons. The tallest volcano in the Solar System, Olympus Mons, is to its northwest. Its name comes from a
corresponding albedo feature on a map by Giovanni Schiaparelli, which he named in turn after the legendary Roman forest of Arsia Silva.
</item 20>

<item 21>
Charles T. Kowal
Charles Thomas Kowal (November 8, 1940 – November 28, 2011) was an American astronomer known for his observations and discoveries in the Solar System. As a
staff astronomer at Caltech's Mount Wilson and Palomar Mountain observatories between 1961 and 1984, he found the first of a new class of Solar System objects,
the centaurs, discovered two moons of the planet Jupiter, and discovered or co-discovered a number of asteroids, comets and supernovae. He was awarded the James
Craig Watson Medal for his contributions to astronomy in 1979.
</item 21>

<item 22>
Hoek Glacier
Hoek Glacier () is a glacier flowing into Dimitrov Cove northeast of Veshka Point on the northwest coast of Velingrad Peninsula on Graham Coast in Graham Land,
Antarctica, southward of the Llanquihue Islands. It was charted by the British Graham Land Expedition under John Rymill, 1934–37, and was named by the UK
Antarctic Place-Names Committee in 1959 for Henry W. Hoek (1878–1951), a pioneer Swiss (formerly German) ski-mountaineer and author of one of the earliest
skiing manuals.
</item 22>

<item 23>
Minstrel Point
Minstrel Point is a point about midway between Cape Lindsey and Cape Yelcho on the west coast of Elephant Island, in the South Shetland Islands off Antarctica.
It was named by the UK Joint Services Expedition to Elephant Island of 1970–71, after the brig "Minstrel" (Captain MacGregor), a sealer from London, which
anchored north of this feature in February 1821.
</item 23>

<item 24>
Nebular hypothesis
The nebular hypothesis is the most widely accepted model in the field of cosmogony to explain the formation and evolution of the Solar System (as well as other
planetary systems). It suggests that the Solar System formed from nebulous material. The theory was developed by Immanuel Kant and published in his Allgemeine
Naturgeschichte und Theorie des Himmels (``Universal Natural History and Theory of the Heavens ''), published in 1755. Originally applied to the Solar System,
the process of planetary system formation is now thought to be at work throughout the Universe. The widely accepted modern variant of the nebular hypothesis is
the solar nebular disk model (SNDM) or solar nebular model. It offered explanations for a variety of properties of the Solar System, including the nearly
circular and coplanar orbits of the planets, and their motion in the same direction as the Sun's rotation. Some elements of the original nebular hypothesis are
echoed in modern theories of planetary formation, but most elements have been superseded.
</item 24>

<item 25>
Marinus (crater)
Marinus is a lunar impact crater that is located near the southeastern limb of the Moon. At this location it is viewed at an oblique angle from the Earth,
limiting the amount of detail that can be observed. It lies due north of the slightly larger and dark-floored crater Oken. To the east is the northern part of
the Mare Australe.
</item 25>

<item 26>
Mars 4
Mars 4 was launched by a Proton-K carrier rocket, a Blok D upper stage, flying from Baikonur Cosmodrome Site 81/23. The launch occurred at 19:30:59 UTC on 21
July 1973, with the first three stages placing the spacecraft and upper stage into a low Earth parking orbit before the Blok D fired to propel Mars 4 into
heliocentric orbit bound for Mars.
</item 26>

<item 27>
Dalton Minimum
The Dalton Minimum was a period of low sunspot count, representing low solar activity, named after the English meteorologist John Dalton, lasting from about
1790 to 1830 or 1796 to 1820, corresponding to the period solar cycle 4 to solar cycle 7.
</item 27>

<item 28>
Adolf Fredrik Lindblad
Adolf Fredrik Lindblad (1 February 1801, Skänninge – 23 August 1878, Linköping) was a Swedish composer from the Romantic era. He is mostly known for his
compositions of Swedish song or "lieder", of which he produced over 200. His other well-known compositions include his "Symphony No. 1 in C major", "Symphony
No. 2 in D major", and an opera titled "Frondörerna" ("The Rebels"). He was a well-respected friend of Felix Mendelssohn, and had a collaborative relationship
with the famous Swedish soprano, Jenny Lind.
</item 28>

<item 29>
788 Hohensteina
788 Hohensteina is a main-belt asteroid discovered on April 4, 1914, by Franz Kaiser at Heidelberg-Königstuhl State Observatory. Named for castle Hohenstein
located in the Taunus mountains.
</item 29>

<item 30>
Olympus Mons
Olympus Mons (; Latin for Mount Olympus) is a very large shield volcano on the planet Mars. The volcano has a height of nearly 22 km (13.6 mi or 72,000 ft) as
measured by the Mars Orbiter Laser Altimeter (MOLA). Olympus Mons is about two and a half times Mount Everest's height above sea level. It is the largest
volcano, the tallest planetary mountain, and the second tallest mountain currently discovered in the Solar System, comparable to Rheasilvia on Vesta. In terms
of surface area, Olympus Mons is the second-largest volcano in the solar system, second only to Earth's Tamu Massif. Olympus Mons is the youngest of the large
volcanoes on Mars, having formed during Mars's Hesperian Period. It had been known to astronomers since the late 19th century as the albedo feature Nix Olympica
(Latin for "Olympic Snow"). Its mountainous nature was suspected well before space probes confirmed its identity as a mountain.
</item 30>

<item 31>
History of timekeeping devices
The oldest known sundial is from Egypt; it dates back to around 1500 BC (19th Dynasty), and was discovered in the Valley of the Kings in 2013. Sundials have
their origin in shadow clocks, which were the first devices used for measuring the parts of a day. Ancient Egyptian obelisks, constructed about 3500 BC, are
also among the earliest shadow clocks.
</item 31>

<item 32>
Høgskotet Spur
Høgskotet Spur () is a high rock spur on the north side of Borg Mountain, in the Borg Massif of Queen Maud Land, Antarctica. It was mapped by Norwegian
cartographers from surveys and air photos by the Norwegian–British–Swedish Antarctic Expedition (1949–52) and named Høgskotet (the high bulkhead).
</item 32>

<item 33>
541 Deborah
Deborah (minor planet designation: 541 Deborah) is a minor planet orbiting the Sun. It was discovered by Max Wolf on August 4, 1904. The semi-major axis of the
orbit lies just inside the 5/2 Kirkwood gap, located at 2.824 AU. It was named after the biblical character Deborah.
</item 33>

<item 34>
Sigrid Brahe
Sigrid Brahe was the daughter of count Per Brahe the Elder and Beata Stenbock and niece of queen dowager Catherine Stenbock, and sister of Erik Brahe
(1552–1614), Gustaf Brahe (1558–1615), Margareta Brahe (1559–1638), Magnus Brahe (1564–1633) and Abraham Brahe (1569–1630). After the death of queen Catherine
Jagiellon in 1583, king John III of Sweden had plans to marry her, but gave up the plan in consideration for the opposition of his siblings and instead married
Gunilla Bielke in 1585. Instead, her family engaged her to count Erik Bielke af Åkerö upon the wish of the family and queen Gunilla Bielke. The engagement was
made against the will of Sigrid Brahe, who was in love with baron Johan Nilsson Gyllenstierna.
</item 34>

<item 35>
RX J1856.5−3754
RX J1856.5−3754 (also called RX J185635−3754, RX J185635−375, and various other designations) is a nearby neutron star in the constellation Corona Australis.
</item 35>

<item 36>
Solar energy
In 1975, the first practical solar boat was constructed in England. By 1995, passenger boats incorporating PV panels began appearing and are now used
extensively. In 1996, Kenichi Horie made the first solar powered crossing of the Pacific Ocean, and the sun21 catamaran made the first solar powered crossing of
the Atlantic Ocean in the winter of 2006–2007. There were plans to circumnavigate the globe in 2010.
</item 36>

<item 37>
Year
The Julian year, as used in astronomy and other sciences, is a time unit defined as exactly 365.25 days. This is the normal meaning of the unit ``year
''(symbol`` a'' from the Latin annus) used in various scientific contexts. The Julian century of 7004365250000000000 ♠ 36 525 days and the Julian millennium of
7005365250000000000 ♠ 365 250 days are used in astronomical calculations. Fundamentally, expressing a time interval in Julian years is a way to precisely
specify how many days (not how many ``real ''years), for long time intervals where stating the number of days would be unwieldy and unintuitive. By convention,
the Julian year is used in the computation of the distance covered by a light - year.
</item 37>

<item 38>
Frederick de Houtman
Frederick de Houtman (1571 – 21 October 1627), or Frederik de Houtman, was a Dutch explorer who sailed along the Western coast of Australia en route to Batavia,
known today as Jakarta in Indonesia. He made observations of the southern stars and possibly contributed to the creation of 12 new southern constellations.
</item 38>

<item 39>
Valles Marineris
Valles Marineris (Latin for "Mariner Valleys", named after the "Mariner 9" Mars orbiter of 1971–72 which discovered it) is a system of canyons that runs along
the Martian surface east of the Tharsis region. At more than long, wide and up to deep, Valles Marineris is one of the largest canyons of the Solar System,
surpassed in length only by the rift valleys of Earth.
</item 39>

<item 40>
Silversun
Silversun is a science fiction children's television series made in Australia by the Australian Broadcasting Corporation (ABC). The show features the adventures
of the adolescent members of the crew of the "Star Runner," an interstellar spaceship carrying a cargo of 550 cryonically suspended colonists ("cryons") to
their new home, the Silver Sun.
</item 40>

<item 41>
The North Star (anti-slavery newspaper)
The North Star was a nineteenth - century anti-slavery newspaper published from the Talman Building in Rochester, New York by abolitionist Frederick Douglass.
The paper commenced publication on December 3, 1847 and ceased as The North Star in June 1851 when it merged with Gerrit Smith's Liberty Party Paper (based in
Syracuse, New York) to form Frederick Douglass' Paper. The North Star's slogan was ``Right is of no Sex -- Truth is of no Color -- God is the Father of us all,
and we are all Brethren. ''
</item 41>

<item 42>
The Stars and Stripes Forever
In his autobiography, Marching Along, Sousa wrote that he composed the march on Christmas Day, 1896. He was on an ocean liner on his way home from a vacation
with his wife in Europe and had just learned of the recent death of David Blakely, the manager of the Sousa Band. He composed the march in his head and
committed the notes to paper on arrival in the United States. It was first performed at Willow Grove Park, just outside Philadelphia, on May 14, 1897, and was
immediately greeted with enthusiasm. Following an Act of Congress in 1987, it was officially adopted as the national march of the United States of America.
</item 42>

<item 43>
Oxygen
Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites, but were long unable to
obtain reference values for the isotope ratios in the Sun, believed to be the same as those of the primordial solar nebula. Analysis of a silicon wafer exposed
to the solar wind in space and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than does the Earth. The
measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of dust grains that
formed the Earth.
</item 43>

<item 44>
Wiechert (crater)
Wiechert is a lunar impact crater that is located in the southern region of the Moon's far side. It lies to the southeast of the huge walled plain Schrödinger,
less than 170 km from the southern pole.
</item 44>

<item 45>
Mars 5
Mars 5 was launched by a Proton-K carrier rocket with a Blok D upper stage, flying from Baikonur Cosmodrome Site 81/24. The launch occurred at 18:55:48 UTC on
25 July 1973, with the first three stages placing the spacecraft and upper stage into a low Earth parking orbit before the Blok D fired to propel Mars 5 into
heliocentric orbit bound for Mars.
</item 45>

<item 46>
Antarctica
Meteorites from Antarctica are an important area of study of material formed early in the solar system; most are thought to come from asteroids, but some may
have originated on larger planets. The first meteorite was found in 1912, and named the Adelie Land meteorite. In 1969, a Japanese expedition discovered nine
meteorites. Most of these meteorites have fallen onto the ice sheet in the last million years. Motion of the ice sheet tends to concentrate the meteorites at
blocking locations such as mountain ranges, with wind erosion bringing them to the surface after centuries beneath accumulated snowfall. Compared with
meteorites collected in more temperate regions on Earth, the Antarctic meteorites are well-preserved.
</item 46>

<item 47>
Giovanni Gioseffo dal Sole
Giovanni Gioseffo dal Sole (10 December 1654 – 22 July 1719) was an Italian painter and engraver from Bologna, active in the late-Baroque period. Upon the death
of Carlo Cignani, Gioseffo dal Sole became among the most prominent painters in Bologna, described as the "Guido Moderno".
</item 47>

<item 48>
Galactic year
The galactic year, also known as a cosmic year, is the duration of time required for the Sun to orbit once around the center of the Milky Way Galaxy. Estimates
of the length of one orbit range from 225 to 250 million terrestrial years. The Solar System is traveling at an average speed of 828,000 km / h (230 km / s) or
514,000 mph (143 mi / s) within its trajectory around the galactic center, a speed at which an object could circumnavigate the Earth's equator in 2 minutes and
54 seconds; that speed corresponds to approximately 1 / 1300 of the speed of light.
</item 48>

<item 49>
Nebular hypothesis
The birth of the modern widely accepted theory of planetary formation -- the solar nebular disk model (SNDM) -- can be traced to the Soviet astronomer Victor
Safronov. His 1969 book Evolution of the protoplanetary cloud and formation of the Earth and the planets, which was translated to English in 1972, had a long -
lasting effect on the way scientists think about the formation of the planets. In this book almost all major problems of the planetary formation process were
formulated and some of them solved. Safronov's ideas were further developed in the works of George Wetherill, who discovered runaway accretion. While originally
applied only to the Solar System, the SNDM was subsequently thought by theorists to be at work throughout the Universe; as of 1 December 2017 astronomers have
discovered 3,710 extrasolar planets in our galaxy.
</item 49>

<item 50>
Grans Brewery
The Grans Brewery (Grans Bryggeri AS) is a brewery founded in 1899 in Sandefjord, Norway. The bane was "Sandefjord Bryggeri og Mineralvandfabrik A/S" until
1965. After two generations of Guttorm Gran (senior and junior) in the management, Trygve Christophersen was employed as CEO in 2001.
</item 50>

<item 51>
Erna Solberg
Erna Solberg (; born 24 February 1961) is a Norwegian politician serving as Prime Minister of Norway since 2013 and Leader of the Conservative Party since May
2004.
</item 51>

<item 52>
Sand, Hedmark
Sand is the administrative centre of Nord-Odal municipality, Norway. It is located at between two lakes; Råsen and the northwestern arm of Storsjøen. Its
population (SSB 2012) is 1019.
</item 52>

<item 53>
Gender symbol
The two standard sex symbols are the Mars symbol ♂ (often considered to represent a shield and spear) for male and Venus symbol ♀ (often considered to represent
a bronze mirror with a handle) for female, derived from astrological symbols, denoting the classical planets Mars and Venus, respectively. They were first used
to denote the effective sex of plants (i.e. sex of individual in a given crossbreed, since most plants are hermaphroditic) by Carl Linnaeus in 1751.
</item 53>

<item 54>
Project Daedalus
Project Daedalus was a study conducted between 1973 and 1978 by the British Interplanetary Society to design a plausible unmanned interstellar spacecraft.
Intended mainly as a scientific probe, the design criteria specified that the spacecraft had to use existing or near-future technology and had to be able to
reach its destination within a human lifetime. Alan Bond led a team of scientists and engineers who proposed using a fusion rocket to reach Barnard's Star 5.9
light years away. The trip was estimated to take 50 years, but the design was required to be flexible enough that it could be sent to any other target star.
</item 54>

<item 55>
Striation Valley
Striation Valley is a valley trending south-east towards George VI Sound, lying immediately north of Jupiter Glacier, near the east coast of Alexander Island,
Antarctica. The valley was first surveyed by a field party from the Department of Geography at the University of Aberdeen, with British Antarctic Survey
support, in 1978-79. The name derives from glacial striations found on rocks in the valley. The site lies within Antarctic Specially Protected Area (ASPA)
No.147.
</item 55>

<item 56>
Jupiter
Jupiter has been called the Solar System's vacuum cleaner, because of its immense gravity well and location near the inner Solar System. It receives the most
frequent comet impacts of the Solar System's planets. It was thought that the planet served to partially shield the inner system from cometary bombardment.
However, recent computer simulations suggest that Jupiter does not cause a net decrease in the number of comets that pass through the inner Solar System, as its
gravity perturbs their orbits inward roughly as often as it accretes or ejects them. This topic remains controversial among scientists, as some think it draws
comets towards Earth from the Kuiper belt while others think that Jupiter protects Earth from the alleged Oort cloud. Jupiter experiences about 200 times more
asteroid and comet impacts than Earth.A 1997 survey of early astronomical records and drawings suggested that a certain dark surface feature discovered by
astronomer Giovanni Cassini in 1690 may have been an impact scar. The survey initially produced eight more candidate sites as potential impact observations that
he and others had recorded between 1664 and 1839. It was later determined, however, that these candidate sites had little or no possibility of being the results
of the proposed impacts.More recent discoveries include the following:
</item 56>

<item 57>
NGC 47
NGC 47 (also known as NGC 58, MCG -1-1-55, IRAS00119-0726 and PGC 967) is a barred spiral galaxy in the constellation Cetus, discovered in 1886 by Ernst Wilhelm
Leberecht Tempel. Its alternate name NGC 58 is due to the observation by Lewis Swift, who was unaware that Tempel had already discovered the celestial object
earlier. It appears as a small, faint spiral nebula with a bright core and is slightly oval.
</item 57>

<item 58>
Wonders of the Solar System
Wonders of the Solar System is a 2010 television series co-produced by the BBC and Science Channel, and hosted by physicist Brian Cox. "Wonders of the Solar
System" was first broadcast in the United Kingdom on BBC Two on 7 March 2010. The series comprises five episodes, each of which focuses on an aspect of the
Solar System and features a 'wonder' relevant to the theme. The series was described as one of the most successful to appear on BBC Two in recent years. An
accompanying book with the same name was also published.
</item 58>

<item 59>
Hellenistic period
Astronomers like Hipparchus (c. 190 – c. 120 BC) built upon the measurements of the Babylonian astronomers before him, to measure the precession of the Earth.
Pliny reports that Hipparchus produced the first systematic star catalog after he observed a new star (it is uncertain whether this was a nova or a comet) and
wished to preserve astronomical record of the stars, so that other new stars could be discovered. It has recently been claimed that a celestial globe based on
Hipparchus's star catalog sits atop the broad shoulders of a large 2nd-century Roman statue known as the Farnese Atlas. Another astronomer, Aristarchos of Samos
developed a heliocentric system.
</item 59>

<item 60>
Denmark in the Eurovision Song Contest 1993
Denmark was represented at the Eurovision Song Contest 1993 by the Tommy Seebach Band and "Under stjernerne på himlen", the winners of the Danish national
final, Dansk Melodi Grand Prix 1993.
</item 60>

<item 61>
Solana, Florida
Solana is an unincorporated community and census-designated place (CDP) in Charlotte County, Florida, United States. The population was 742 at the 2010 census.
It is part of the Punta Gorda, Florida Metropolitan Statistical Area.
</item 61>

<item 62>
History of science
Indian astronomer and mathematician Aryabhata (476-550), in his Aryabhatiya (499) introduced a number of trigonometric functions (including sine, versine,
cosine and inverse sine), trigonometric tables, and techniques and algorithms of algebra. In 628 AD, Brahmagupta suggested that gravity was a force of
attraction. He also lucidly explained the use of zero as both a placeholder and a decimal digit, along with the Hindu-Arabic numeral system now used universally
throughout the world. Arabic translations of the two astronomers' texts were soon available in the Islamic world, introducing what would become Arabic numerals
to the Islamic World by the 9th century. During the 14th–16th centuries, the Kerala school of astronomy and mathematics made significant advances in astronomy
and especially mathematics, including fields such as trigonometry and analysis. In particular, Madhava of Sangamagrama is considered the "founder of
mathematical analysis".
</item 62>

<item 63>
Montes Carpatus
Montes Carpatus is a mountain range that forms the southern edge of the Mare Imbrium on the Moon. The selenographic coordinates of this range are 14.5° N, 24.4°
W, and the formation has an overall diameter of . They were named by astronomer Johann Heinrich von Mädler after the Carpathian Mountains in Central Europe.
</item 63>

<item 64>
Gamla stan metro station
Gamla stan metro station is a station of the Stockholm metro, located in the district of Gamla stan. It is served by the Red and the Green lines. The station
was opened on 24 November 1957 as part of the connection between Slussen and Hötorget which thereby connected east and west parts of the green line. On 5 April
1964, the first stretch of the Red line, between T-Centralen and Fruängen, was opened.
</item 64>

<item 65>
GD 40
GD 40 is a white dwarf in the constellation Cetus. The star's spectrum has been found to show traces of external of metal contamination due to disruption of an
extrasolar dwarf planet or an asteroid. The disrupted object should have had roughly the same mass of the Solar System asteroid 3 Juno.
</item 65>

<item 66>
557 Violetta
Violetta (minor planet designation: 557 Violetta) is a minor planet orbiting the Sun that was discovered by German astronomer Max Wolf on 26 January 1905 in
Heidelberg. In light of M. F. Wolf's penchant ca. 1905 for naming asteroids after operatic heroines, it is likely that 557 Violetta is named after the
protagonist of Giuseppe Verdi's famous opera "La Traviata".
</item 66>

<item 67>
European Space Operations Centre
The European Space Operations Centre (ESOC) serves as the main mission control centre for the European Space Agency (ESA) and is located in Darmstadt, Germany.
ESOC's primary function is the operation of unmanned spacecraft on behalf of ESA and the launch and early orbit phases (LEOP) of ESA and third-party missions.
The Centre is also responsible for a range of operations-related activities within ESA and in cooperation with ESA's industry and international partners,
including ground systems engineering, software development, flight dynamics and navigation, development of mission control tools and techniques and space debris
studies.
</item 67>

<item 68>
The Stars Look Very Different Today
The Stars Look Very Different Today is the 11th album by bassist Ben Allison. It was released on Allison's own Sonic Camera label on December 3, 2013.
</item 68>

<item 69>
2997 Cabrera
It was discovered by the Felix Aguilar Observatory at Leoncito Astronomical Complex, Argentina, on 17 June 1974. It orbits the Sun in the central main-belt at a
distance of 2.0–3.1 AU once every 4 years and 1 month (1,492 days). Its orbit has an eccentricity of 0.20 and an inclination of 7° with respect to the ecliptic.
</item 69>

<item 70>
PSR J1719−1438
PSR J1719-1438 was discovered in 2011 by the High Time Resolution Survey, a radio astronomy search for astronomical objects that rapidly vary in radio
brightness, such as pulsars. Timing measurements using the Parkes Telescope and Lovell Telescope showed that it has a low-mass companion: PSR J1719-1438 b. The
companion has a mass similar to that of Jupiter, but 40% of the diameter. It orbits the pulsar with a period of 2 hours 10 minutes and 37 seconds, at a distance
of around 600,000 km (0.89 solar radii). The companion is likely the remnant of a star whose outer layers were siphoned off by the more massive pulsar.
Calculations show the companion has a minimum density of 23 grams per cubic centimeter and is probably an ultra-low-mass carbon–oxygen white dwarf.
</item 70>

<item 71>
81 Ceti
81 Ceti (abbreviated 81 Cet) is the Flamsteed designation of a G-type giant star approximately 331 light years away in the constellation of Cetus. Based on its
mass of 2.4 solar masses, it was an A-type star when it was a main-sequence star.
</item 71>

<item 72>
Sun
The Sun is the star at the center of the Solar System. It is a nearly perfect sphere of hot plasma, with internal convective motion that generates a magnetic
field via a dynamo process. It is by far the most important source of energy for life on Earth. Its diameter is about 1.39 million kilometers, i.e. 109 times
that of Earth, and its mass is about 330,000 times that of Earth, accounting for about 99.86% of the total mass of the Solar System. About three quarters of the
Sun's mass consists of hydrogen (~ 73%); the rest is mostly helium (~ 25%), with much smaller quantities of heavier elements, including oxygen, carbon, neon,
and iron.
</item 72>

<item 73>
Harmony Point
Harmony Point is a point which lies close west of Harmony Cove and forms the western extremity of Nelson Island, in the South Shetland Islands of Antarctica. It
was charted in 1935 by Discovery Investigations personnel on the "Discovery II", and named from association with Harmony Cove.
</item 73>

<item 74>
Lunar distance (astronomy)
Lunar distance (LD or Δ ⊕ L (\ textstyle\ Delta _ (\ oplus L))), also called Earth -- Moon distance, Earth -- Moon characteristic distance, or distance to the
Moon, is a unit of measure in astronomy. It is the average distance from the center of Earth to the center of the Moon. More technically, it is the mean
semi-major axis of the geocentric lunar orbit. It may also refer to the time - averaged distance between the centers of the Earth and the Moon, or less
commonly, the instantaneous Earth -- Moon distance. The lunar distance is approximately a quarter of a million miles (7008400000000000000 ♠ 400 000 km).
</item 74>

<item 75>
Høgsenga Crags
The Høgsenga Crags () are high rock crags which form the northern extremity of Breplogen Mountain in the Mühlig-Hofmann Mountains of Queen Maud Land,
Antarctica. They were mapped from surveys and air photos by the Sixth Norwegian Antarctic Expedition (1956–60) and named Høgsenga (the high bed).
</item 75>

<item 76>
Olbers' paradox
In astrophysics and physical cosmology, Olbers' paradox, named after the German astronomer Heinrich Wilhelm Olbers (1758–1840), also known as the "dark night
sky paradox", is the argument that the darkness of the night sky conflicts with the assumption of an infinite and eternal static universe. The darkness of the
night sky is one of the pieces of evidence for a dynamic universe, such as the Big Bang model. In the hypothetical case that the universe is static, homogeneous
at a large scale, and populated by an infinite number of stars, then any line of sight from Earth must end at the (very bright) surface of a star and hence the
night sky should be completely illuminated and very bright. This contradicts the observed darkness and non-uniformity of the night.
</item 76>

<item 77>
Space Race
The US reacted to the Luna program by embarking on the Ranger program in 1959, managed by NASA's Jet Propulsion Laboratory. The Block I Ranger 1 and Ranger 2
suffered Atlas-Agena launch failures in August and November 1961. The 727-pound (330 kg) Block II Ranger 3 launched successfully on January 26, 1962, but missed
the Moon. The 730-pound (330 kg) Ranger 4 became the first US spacecraft to reach the Moon, but its solar panels and navigational system failed near the Moon
and it impacted the far side without returning any scientific data. Ranger 5 ran out of power and missed the Moon by 725 kilometers (391 nmi) on October 21,
1962. The first successful Ranger mission was the 806-pound (366 kg) Block III Ranger 7 which impacted on July 31, 1964.
</item 77>

<item 78>
Shadow Star
Shadow Star, known in Japan as , is a Japanese manga series created by Mohiro Kitoh, originally serialized in Kodansha's seinen magazine "Afternoon". The
Japanese name is an abbreviation of , which roughly translates to "Corpse of a Star; A Precious Child". In the United States, it was licensed by Dark Horse and
serialized in "Super Manga Blast!".
</item 78>

<item 79>
Solgränd
Solgränd (Swedish: "Sun Alley") is an alley in Gamla stan, the old town of Stockholm, Sweden. It connects the Stortorget square to the street Prästgatan. It is
a parallel street to Storkyrkobrinken, Ankargränd, Spektens gränd, and Kåkbrinken.
</item 79>

<item 80>
History of the Goddard Space Flight Center
Goddard Space Flight Center is NASA's first, and oldest, space center. It is named after Dr. Robert H. Goddard, the father of modern rocketry. Throughout its
history, the center has managed, developed, and operated many notable missions, including the Cosmic Background Explorer, the Hubble Space Telescope, the
Tracking and Data Relay Satellite System (TDRSS), the Lunar Reconnaissance Orbiter, and the Solar Dynamics Observatory.
</item 80>

<item 81>
Pavonis Mons
Pavonis Mons (Latin for "peacock mountain") is a large shield volcano located in the Tharsis region of the planet Mars. It is the middle member of a chain of
three volcanic mountains (collectively known as the Tharsis Montes) that straddle the Martian equator between longitudes 235°E and 259°E. The volcano was
discovered by the Mariner 9 spacecraft in 1971, and was originally called Middle Spot. Its name formally became Pavonis Mons in 1973. The equatorial location of
its peak and its height make it the ideal terminus for a space elevator, and it has often been proposed as a space elevator location, especially in science
fiction.
</item 81>

<item 82>
Schmidt Ocean Institute
The Schmidt Ocean Institute is a non-profit private foundation focused on oceanography, founded in March 2009 by Eric Schmidt and Wendy Schmidt. The Institute’s
goal is to advance ocean exploration, discovery, and knowledge using technological advances, data-rich observation and analysis, and open sharing of
information.
</item 82>

<item 83>
Saturn
Saturn has an intrinsic magnetic field that has a simple, symmetric shape – a magnetic dipole. Its strength at the equator – 0.2 gauss (20 µT) – is
approximately one twentieth of that of the field around Jupiter and slightly weaker than Earth's magnetic field. As a result, Saturn's magnetosphere is much
smaller than Jupiter's. When Voyager 2 entered the magnetosphere, the solar wind pressure was high and the magnetosphere extended only 19 Saturn radii, or 1.1
million km (712,000 mi), although it enlarged within several hours, and remained so for about three days. Most probably, the magnetic field is generated
similarly to that of Jupiter – by currents in the liquid metallic-hydrogen layer called a metallic-hydrogen dynamo. This magnetosphere is efficient at
deflecting the solar wind particles from the Sun. The moon Titan orbits within the outer part of Saturn's magnetosphere and contributes plasma from the ionized
particles in Titan's outer atmosphere. Saturn's magnetosphere, like Earth's, produces aurorae.
</item 83>

<item 84>
Dorsa Barlow
Dorsa Barlow is a wrinkle ridge system on the Moon, in Mare Tranquilitatis near the border with Mare Serenitatis, centered at . It is about 110 km long and was
named after British crystallographer William Barlow in 1976.
</item 84>

<item 85>
Heinz in the Moon
Heinz in the Moon (German: Heinz im Mond) is a 1934 German comedy film directed by Robert A. Stemmle and starring Heinz Rühmann, Rudolf Platte and Annemarie
Sörensen. Stemmle renamed the title from Hans to Heinz to take advantage of the star's popularity.
</item 85>

<item 86>
Battle of the Sound
The naval Battle of the Sound took place on 8 November 1658 (29 October O.S.) during the Second Northern War, near the Sound or Øresund, just north of the
Danish capital, Copenhagen. Sweden had invaded Denmark and an army under Charles X of Sweden had Copenhagen itself under siege. The Dutch fleet was sent to
prevent Sweden from gaining control of both sides of the Sound and thereby controlling access to the Baltic Sea as well as of its trade.
</item 86>

<item 87>
Deuteronilus Mensae
Deuteronilus Mensae is a region on Mars 937 km across and centered at . It covers 344°–325° West and 40°–48° North. Deuteronilus region lies just to the north
of Arabia Terra and is included in the Ismenius Lacus quadrangle. It is along the dichotomy boundary, that is between the old, heavily cratered southern
highlands and the low plains of the northern hemisphere. The region contains flat-topped knobby terrain that may have been formed by glaciers at some time in
the past. Deuteronilus Mensae is to the immediate west of Protonilus Mensae and Ismeniae Fossae. Glaciers persist in the region in modern times, with at least
one glacier estimated to have formed as recently as 100,000 to 10,000 years ago. Recent evidence from the radar on the Mars Reconnaissance Orbiter has shown
that parts of Deuteronilus Mensae do indeed contain ice.
</item 87>

<item 88>
Medea Dome
Medea Dome () is a snow dome, high, marking the eastern end of Philippi Rise on the east coast of Graham Land, Antarctica. It was surveyed by the Falkland
Islands Dependencies Survey in 1953, and was named in 1956 by the UK Antarctic Place-Names Committee in association with Jason Peninsula; in Greek mythology
Medea helped Jason to obtain the Golden Fleece and later became his wife.
</item 88>

<item 89>
Antarctica
Aristotle wrote in his book Meteorology about an Antarctic region in c. 350 B.C. Marinus of Tyre reportedly used the name in his unpreserved world map from the
2nd century A.D. The Roman authors Hyginus and Apuleius (1–2 centuries A.D.) used for the South Pole the romanized Greek name polus antarcticus, from which
derived the Old French pole antartike (modern pôle antarctique) attested in 1270, and from there the Middle English pol antartik in a 1391 technical treatise by
Geoffrey Chaucer (modern Antarctic Pole).
</item 89>

<item 90>
Solis Glacier
Solis Glacier is a glacier on Greenwich Island in the South Shetland Islands, Antarctica extending 2.8 km in southeast-northwest direction and 1.8 km in
southwest-northeast direction and draining the north slopes of Breznik Heights to flow northwestwards into Yankee Harbour.
</item 90>

<item 91>
Strange Planet
Strange Planet is a 1999 Australian comedy directed by Emma-Kate Croghan and starring Claudia Karvan. It was Croghan's follow up to "Love and Other
Catastrophes" and used many of the same cast and crew.
</item 91>

<item 92>
Noon
Solar noon is when the Sun transits the local celestial meridian; this is when the sun is at its highest altitude in the sky, at 12 noon apparent solar time.
The local or clock time of solar noon depends on the longitude and date.
</item 92>

<item 93>
WASP-12
In 2008, the extrasolar planet WASP-12b was discovered orbiting WASP-12 by the transit method. Its high carbon-to-oxygen ratio indicates that rocky planets that
might have formed in the star system; it may be a carbon planet.
</item 93>

<item 94>
Avicenna
Avicenna's astronomical writings had some influence on later writers, although in general his work could be considered less developed than Alhazen or Al-Biruni.
One important feature of his writing is that he considers mathematical astronomy as a separate discipline to astrology. He criticized Aristotle's view of the
stars receiving their light from the Sun, stating that the stars are self-luminous, and believed that the planets are also self-luminous. He claimed to have
observed Venus as a spot on the Sun. This is possible, as there was a transit on May 24, 1032, but Avicenna did not give the date of his observation, and modern
scholars have questioned whether he could have observed the transit from his location at that time; he may have mistaken a sunspot for Venus. He used his
transit observation to help establish that Venus was, at least sometimes, below the Sun in Ptolemaic cosmology, i.e. the sphere of Venus comes before the sphere
of the Sun when moving out from the Earth in the prevailing geocentric model.
</item 94>

<item 95>
Guardians of the Galaxy (film)
Perlman began working on the screenplay in 2009. Producer Kevin Feige first publicly mentioned Guardians of the Galaxy as a potential film in 2010 and Marvel
Studios announced it was in active development at the San Diego Comic - Con International in July 2012. Gunn was hired to write and direct the film that
September. In February 2013, Pratt was hired to play Peter Quill / Star - Lord, and the supporting cast members were subsequently confirmed. Principal
photography began in July 2013 at Shepperton Studios in England, with filming continuing in London before wrapping up in October 2013. Post-production was
finished on July 7, 2014.
</item 95>

<item 96>
Matej Sternen
Sternen was born in Verd, now part of the Carniolan municipality of Vrhnika, then part of the Austro-Hungarian Empire. He attended the secondary school in Krško
and attended technical school in Graz between 1888 and 1891. After finishing the school in Graz, he enrolled at the Academy of Fine Arts in Vienna. In 1897 he
left Vienna for Munich, where he studied at Anton Ažbe's private art school. He lived and worked in the Bavarian capital until Ažbe's death in 1905.
</item 96>

<item 97>
Gordon J. Garradd
Garradd was born in Australia and lived his early life in Sydney, Canberra, Oberon, and Tamworth. Astronomy has been an interest since his childhood, and he has
built many telescopes himself, starting with a 20 cm (8") f/7 Newtonian while still in high school, graduating to making mirrors up to 46 cm (18″) diameter and
mounts up to the fork mount for the 46 cm f/5.4 Newtonian, and German equatorial mounted 25 cm (10") f/4.1 that he used for observing near-Earth asteroids and
comets.
</item 97>

<item 98>
Moons of Jupiter
There are 69 known moons of Jupiter. This gives Jupiter the largest number of moons with reasonably stable orbits of any planet in the Solar System. The most
massive of the moons are the four Galilean moons, which were independently discovered in 1610 by Galileo Galilei and Simon Marius and were the first objects
found to orbit a body that was neither Earth nor the Sun. From the end of the 19th century, dozens of much smaller Jovian moons have been discovered and have
received the names of lovers or daughters of the Roman god Jupiter or his Greek equivalent Zeus. The Galilean moons are by far the largest and most massive
objects to orbit Jupiter, with the remaining 65 known moons and the rings together comprising just 0.003% of the total orbiting mass.
</item 98>

<item 99>
Olympus Mons
Olympus Mons (/ əˌlɪmpəs ˈmɒnz, oʊ -, - ˈmɒns /; Latin for Mount Olympus) is a very large shield volcano on the planet Mars. By one measure, it has a height of
nearly 22 km (13.6 mi or 72,000 ft). Olympus Mons stands about two and a half times as tall as Mount Everest's height above sea level. It is the tallest
mountain of all planets and other rounded bodies in the Solar System, and is the second tallest mountain in the Solar System overall, after Rheasilvia on the
Asteroid Vesta. It is the youngest of the large volcanoes on Mars, having formed during Mars's Hesperian Period. It is currently the largest volcano discovered
in the Solar System and had been known to astronomers since the late 19th century as the albedo feature Nix Olympica (Latin for ``Olympic Snow ''). Its
mountainous nature was suspected well before space probes confirmed its identity as a mountain.
</item 99>

<item 100>
Mercury (planet)
Mercury is the smallest and innermost planet in the Solar System. Its orbital period around the Sun of 88 days is the shortest of all the planets in the Solar
System. It is named after the Roman deity Mercury, the messenger to the gods.
</item 100>
=== END ITEM id=af84477e18ee378e ===
