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

This file has 1 items.

=== ITEM id=569ae57d7a8a7485 ===
Gold sentences and facts:
Sentence 0: Some modern scholars, such as Fielding H. Garrison, are of the opinion that the origin of the science of geology can be traced to Persia after the Muslim conquests had come to an end. Abu al-Rayhan al-Biruni (973–1048 CE) was one of the earliest Persian geologists, whose works included the earliest writings on the geology of India, hypothesizing that the Indian subcontinent was once a sea. Drawing from Greek and Indian scientific literature that were not destroyed by the Muslim conquests, the Persian scholar Ibn Sina (Avicenna, 981–1037) proposed detailed explanations for the formation of mountains, the origin of earthquakes, and other topics central to modern geology, which provided an essential foundation for the later development of the science. In China, the polymath Shen Kuo (1031–1095) formulated a hypothesis for the process of land formation: based on his observation of fossil animal shells in a geological stratum in a mountain hundreds of miles from the ocean, he inferred that the land was formed by erosion of the mountains and by deposition of silt.
  Fact 0.0: Some modern scholars, such as Fielding H. Garrison, are of the opinion that the origin of the science of geology can be traced to Persia after the Muslim conquests had come to an end.
  Fact 0.1: Abu al-Rayhan al-Biruni (973–1048 CE) was one of the earliest Persian geologists.
  Fact 0.2: Al-Biruni's works included the earliest writings on the geology of India.
  Fact 0.3: Al-Biruni hypothesized that the Indian subcontinent was once a sea.
  Fact 0.4: The Persian scholar Ibn Sina (Avicenna, 981–1037) drew from Greek and Indian scientific literature that were not destroyed by the Muslim conquests.
  Fact 0.5: Ibn Sina proposed detailed explanations for the formation of mountains.
  Fact 0.6: Ibn Sina proposed detailed explanations for the origin of earthquakes.
  Fact 0.7: Ibn Sina proposed detailed explanations for other topics central to modern geology.
  Fact 0.8: Ibn Sina's explanations provided an essential foundation for the later development of the science.
  Fact 0.9: In China, the polymath Shen Kuo (1031–1095) formulated a hypothesis for the process of land formation.
  Fact 0.10: Shen Kuo's hypothesis was based on his observation of fossil animal shells in a geological stratum in a mountain hundreds of miles from the ocean.
  Fact 0.11: Shen Kuo inferred that the land was formed by erosion of the mountains and by deposition of silt.
Sentence 1: One of the common definitions for "Islamic philosophy" is "the style of philosophy produced within the framework of Islamic culture." Islamic philosophy, in this definition is neither necessarily concerned with religious issues, nor is exclusively produced by Muslims. The Persian scholar Ibn Sina (Avicenna) (980–1037) had more than 450 books attributed to him. His writings were concerned with various subjects, most notably philosophy and medicine. His medical textbook The Canon of Medicine was used as the standard text in European universities for centuries. He also wrote The Book of Healing, an influential scientific and philosophical encyclopedia.
  Fact 1.0: One of the common definitions for "Islamic philosophy" is "the style of philosophy produced within the framework of Islamic culture."
  Fact 1.1: Islamic philosophy in this definition is neither necessarily concerned with religious issues.
  Fact 1.2: Islamic philosophy in this definition is not exclusively produced by Muslims.
  Fact 1.3: The Persian scholar Ibn Sina (Avicenna) (980–1037) had more than 450 books attributed to him.
  Fact 1.4: Ibn Sina's writings were concerned with various subjects, most notably philosophy and medicine.
  Fact 1.5: Ibn Sina's medical textbook The Canon of Medicine was used as the standard text in European universities for centuries.
  Fact 1.6: Ibn Sina also wrote The Book of Healing.
  Fact 1.7: The Book of Healing is an influential scientific and philosophical encyclopedia.

Retrieved items:
<item 1>
Hamilton Owen Rendel
Hamilton Owen Rendel (1843–17 September 1902) designed and installed the original raising mechanism of the Tower Bridge while working for Sir W. G. Armstrong
Mitchell & Company of Newcastle upon Tyne.
</item 1>

<item 2>
David A. Johnston
David Alexander Johnston (December 18, 1949 – May 18, 1980) was an American United States Geological Survey (USGS) volcanologist who was killed by the 1980
eruption of Mount St. Helens in Washington. A principal scientist on the USGS monitoring team, Johnston was killed in the eruption while manning an observation
post away on the morning of May 18, 1980. He was the first to report the eruption, transmitting "Vancouver! Vancouver! This is it!" before he was swept away by
a lateral blast. Despite a thorough search, Johnston's body was never found, but state highway workers discovered remnants of his USGS trailer in 1993.
</item 2>

<item 3>
Historic eruptions of Mount Fuji
Sixteen eruptions of New Fuji have been recorded since 781. Many of the eruptions occurred in the Heian era, with twelve eruptions between 800 and 1083.
Sometimes inactive periods between eruptions lasted for hundreds of years, as in the period between 1083 and 1511, when no eruptions were recorded for over 400
years. At present, there have been no eruptions since the Hoei eruption in 1707 -- 1708, around 300 years ago.
</item 3>

<item 4>
Arnold Schwarzenegger
In 1968, Schwarzenegger and fellow bodybuilder Franco Columbu started a bricklaying business. The business flourished thanks to the pair's marketing savvy and
an increased demand following the 1971 San Fernando earthquake. Schwarzenegger and Columbu used profits from their bricklaying venture to start a mail order
business, selling bodybuilding and fitness-related equipment and instructional tapes.
</item 4>

<item 5>
1960 Valdivia earthquake
The 1960 Valdivia earthquake (Spanish: Terremoto de Valdivia) or Great Chilean earthquake (Gran terremoto de Chile) of 22 May is the most powerful earthquake
ever recorded. Various studies have placed it at 9.4 -- 9.6 on the moment magnitude scale. It occurred in the afternoon (19: 11 GMT, 15: 11 local time), and
lasted approximately 10 minutes. The resulting tsunami affected southern Chile, Hawaii, Japan, the Philippines, eastern New Zealand, southeast Australia and the
Aleutian Islands.
</item 5>

<item 6>
Arsia Mons
Arsia Mons is the southernmost of three volcanos (collectively known as Tharsis Montes) on the Tharsis bulge near the equator of the planet Mars. To its north
is Pavonis Mons, and north of that is Ascraeus Mons. The tallest volcano in the Solar System, Olympus Mons, is to its northwest. Its name comes from a
corresponding albedo feature on a map by Giovanni Schiaparelli, which he named in turn after the legendary Roman forest of Arsia Silva.
</item 6>

<item 7>
Mount McCallum
Mount McCallum () is a peak rising to about immediately northwest of the Mount Marwick, in the Explorers Range of the Bowers Mountains in Antarctica. Following
a proposal by M.G. Laird, leader of a New Zealand Antarctic Research Programme geological party to the area, 1981–82, the mountain was named after New Zealand
scientist and mountaineer G. McCallum, who worked in Antarctica in the 1963–64 season, and who perished in an avalanche on Mount Ruapehu, New Zealand, in 1981.
</item 7>

<item 8>
Karl Popper
He worked in street construction for a short amount of time, but was unable to cope with the heavy labour. Continuing to attend university as a guest student,
he started an apprenticeship as cabinetmaker, which he completed as a journeyman. He was dreaming at that time of starting a daycare facility for children, for
which he assumed the ability to make furniture might be useful. After that he did voluntary service in one of psychoanalyst Alfred Adler's clinics for children.
In 1922, he did his matura by way of a second chance education and finally joined the University as an ordinary student. He completed his examination as an
elementary teacher in 1924 and started working at an after-school care club for socially endangered children. In 1925, he went to the newly founded
Pädagogisches Institut and continued studying philosophy and psychology. Around that time he started courting Josefine Anna Henninger, who later became his
wife.
</item 8>

<item 9>
Photoelectric effect
In 1887, Heinrich Hertz discovered that electrodes illuminated with ultraviolet light create electric sparks more easily. In 1900, while studying black - body
radiation, the German physicist Max Planck suggested that the energy carried by electromagnetic waves could only be released in ``packets ''of energy. In 1905,
Albert Einstein published a paper advancing the hypothesis that light energy is carried in discrete quantized packets to explain experimental data from the
photoelectric effect. This model contributed to the development of quantum mechanics. In 1914, Robert Millikan's experiment supported Einstein's model of the
photoelectric effect. Einstein was awarded the Nobel Prize in 1921 for`` his discovery of the law of the photoelectric effect'', and Millikan was awarded the
Nobel Prize in 1923 for ``his work on the elementary charge of electricity and on the photoelectric effect ''.
</item 9>

<item 10>
History of Rome
After 650 BC, the Etruscans became dominant in Italy and expanded into north - central Italy. Roman tradition claimed that Rome had been under the control of
seven kings from 753 to 509 BC beginning with the mythical Romulus who was said to have founded the city of Rome along with his brother Remus. The last three
kings were said to be Etruscan (at least partially) -- namely Tarquinius Priscus, Servius Tullius and Tarquinius Superbus. (Priscus is said by the ancient
literary sources to be the son of a Greek refugee and an Etruscan mother.) Their names refer to the Etruscan town of Tarquinia.
</item 10>

<item 11>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 11>

<item 12>
Yellowstone Caldera
The caldera formed during the last of three supereruptions over the past 2.1 million years: the Huckleberry Ridge eruption 2.1 million years ago (which created
the Island Park Caldera and the Huckleberry Ridge Tuff); the Mesa Falls eruption 1.3 million years ago (which created the Henry's Fork Caldera and the Mesa
Falls Tuff); and the Lava Creek eruption approximately 630,000 years ago (which created the Yellowstone Caldera and the Lava Creek Tuff).
</item 12>

<item 13>
Great man theory
The great man theory is a 19th - century idea according to which history can be largely explained by the impact of great men, or heroes; highly influential
individuals who, due to either their personal charisma, intelligence, wisdom, or political skill used their power in a way that had a decisive historical
impact. The theory was popularized in the 1840s by Scottish writer Thomas Carlyle, but in 1860 Herbert Spencer formulated a counter-argument that has remained
influential throughout the 20th century to the present: Spencer said that such great men are the products of their societies, and that their actions would be
impossible without the social conditions built before their lifetimes.
</item 13>

<item 14>
Pharaoh Dome
Pharaoh Dome is a lava dome in northwestern British Columbia, Canada, located near Mount Edziza in Mount Edziza Provincial Park. It last erupted during the
Pleistocene epoch.
</item 14>

<item 15>
James Watt
While working as an instrument maker at the University of Glasgow, Watt became interested in the technology of steam engines. He realised that contemporary
engine designs wasted a great deal of energy by repeatedly cooling and reheating the cylinder. Watt introduced a design enhancement, the separate condenser,
which avoided this waste of energy and radically improved the power, efficiency, and cost-effectiveness of steam engines. Eventually he adapted his engine to
produce rotary motion, greatly broadening its use beyond pumping water.
</item 15>

<item 16>
Pierre Berton
Like his father, Pierre Berton worked in Klondike mining camps during his years as a history major at the University of British Columbia, where he also worked
on the student paper "The Ubyssey". He spent his early newspaper career in Vancouver, where at 21 he was the youngest city editor on any Canadian daily,
replacing editorial staff that had been called up during the Second World War.
</item 16>

<item 17>
Mach's principle
In theoretical physics, particularly in discussions of , Mach's principle (or Mach's conjecture) is the name given by Einstein to an imprecise hypothesis often
credited to the physicist and philosopher Ernst Mach. The idea is that the existence of absolute rotation (the distinction of local inertial frames vs. rotating
reference frames) is determined by the large-scale distribution of matter, as exemplified by this anecdote:
</item 17>

<item 18>
Planck constant
The photoelectric effect is the emission of electrons (called "photoelectrons") from a surface when light is shone on it. It was first observed by Alexandre
Edmond Becquerel in 1839, although credit is usually reserved for Heinrich Hertz, who published the first thorough investigation in 1887. Another particularly
thorough investigation was published by Philipp Lenard in 1902. Einstein's 1905 paper discussing the effect in terms of light quanta would earn him the Nobel
Prize in 1921, when his predictions had been confirmed by the experimental work of Robert Andrews Millikan. The Nobel committee awarded the prize for his work
on the photo-electric effect, rather than relativity, both because of a bias against purely theoretical physics not grounded in discovery or experiment, and
dissent amongst its members as to the actual proof that relativity was real.
</item 18>

<item 19>
Karl Popper
After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back
again to the United Kingdom in 1986, settling in Kenley, Surrey.
</item 19>

<item 20>
Frederick Winslow Taylor
Frederick Winslow Taylor Taylor circa 1900 March 20, 1856 (1856 - 03 - 20) Philadelphia, Pennsylvania, U.S. March 21, 1915 (1915 - 03 - 21) (aged 59)
Philadelphia, Pennsylvania, U.S. Cause of death Pneumonia Resting place West Laurel Hill Cemetery Bala Cynwyd, Pennsylvania, U.S. Nationality American Education
Phillips Exeter Academy Alma mater Stevens Institute of Technology (BS) Occupation Efficiency expert Management consultant Known for ``Father ''of the
Scientific management & Efficiency Movement, Father of Industrial Engineering Home town Germantown, Philadelphia, Pennsylvania Spouse (s) Louise M. Spooner
Children Kempton, Robert and Elizabeth (all adopted orphans) Parent (s) Franklin Taylor Emily Annette Winslow Awards Elliott Cresson Medal (1902)
</item 20>

<item 21>
Middle Ages
The ecclesiastical structure of the Roman Empire survived the movements and invasions in the west mostly intact, but the papacy was little regarded, and few of
the western bishops looked to the bishop of Rome for religious or political leadership. Many of the popes prior to 750 were more concerned with Byzantine
affairs and eastern theological controversies. The register, or archived copies of the letters, of Pope Gregory the Great (pope 590–604) survived, and of those
more than 850 letters, the vast majority were concerned with affairs in Italy or Constantinople. The only part of Western Europe where the papacy had influence
was Britain, where Gregory had sent the Gregorian mission in 597 to convert the Anglo-Saxons to Christianity. Irish missionaries were most active in Western
Europe between the 5th and the 7th centuries, going first to England and Scotland and then on to the continent. Under such monks as Columba (d. 597) and
Columbanus (d. 615), they founded monasteries, taught in Latin and Greek, and authored secular and religious works.
</item 21>

<item 22>
Melville J. Herskovits
Melville Jean Herskovits (September 10, 1895 – February 25, 1963) was an American anthropologist who helped establish African and African-American studies in
American academia. He is known for exploring the cultural continuity from African cultures as expressed in African-American communities. He worked with his wife
Frances (Shapiro) Herskovits, also an anthropologist, in the field in South America, the Caribbean and Africa. They jointly wrote several books and monographs
together.
</item 22>

<item 23>
Olbers' paradox
In astrophysics and physical cosmology, Olbers' paradox, named after the German astronomer Heinrich Wilhelm Olbers (1758–1840), also known as the "dark night
sky paradox", is the argument that the darkness of the night sky conflicts with the assumption of an infinite and eternal static universe. The darkness of the
night sky is one of the pieces of evidence for a dynamic universe, such as the Big Bang model. In the hypothetical case that the universe is static, homogeneous
at a large scale, and populated by an infinite number of stars, then any line of sight from Earth must end at the (very bright) surface of a star and hence the
night sky should be completely illuminated and very bright. This contradicts the observed darkness and non-uniformity of the night.
</item 23>

<item 24>
Hellenistic period
Astronomers like Hipparchus (c. 190 – c. 120 BC) built upon the measurements of the Babylonian astronomers before him, to measure the precession of the Earth.
Pliny reports that Hipparchus produced the first systematic star catalog after he observed a new star (it is uncertain whether this was a nova or a comet) and
wished to preserve astronomical record of the stars, so that other new stars could be discovered. It has recently been claimed that a celestial globe based on
Hipparchus's star catalog sits atop the broad shoulders of a large 2nd-century Roman statue known as the Farnese Atlas. Another astronomer, Aristarchos of Samos
developed a heliocentric system.
</item 24>

<item 25>
Mount Hood
The last three eruptions at Mount Hood occurred within the past 1,800 years from vents high on the southwest flank and produced deposits that were distributed
primarily to the south and west along the Sandy and Zigzag rivers. The last eruptive period took place around 220 to 170 years ago, when dacitic lava domes,
pyroclastic flows and mudflows were produced without major explosive eruptions. The prominent Crater Rock just below the summit is hypothesized to be the
remains of one of these now - eroded domes. This period includes the last major eruption of 1781 to 1782 with a slightly more recent episode ending shortly
before the arrival of the explorers Lewis and Clark in 1805. The latest minor eruptive event occurred in August 1907.
</item 25>

<item 26>
Olympus Mons
Olympus Mons (; Latin for Mount Olympus) is a very large shield volcano on the planet Mars. The volcano has a height of nearly 22 km (13.6 mi or 72,000 ft) as
measured by the Mars Orbiter Laser Altimeter (MOLA). Olympus Mons is about two and a half times Mount Everest's height above sea level. It is the largest
volcano, the tallest planetary mountain, and the second tallest mountain currently discovered in the Solar System, comparable to Rheasilvia on Vesta. In terms
of surface area, Olympus Mons is the second-largest volcano in the solar system, second only to Earth's Tamu Massif. Olympus Mons is the youngest of the large
volcanoes on Mars, having formed during Mars's Hesperian Period. It had been known to astronomers since the late 19th century as the albedo feature Nix Olympica
(Latin for "Olympic Snow"). Its mountainous nature was suspected well before space probes confirmed its identity as a mountain.
</item 26>

<item 27>
Gregor von Helmersen
He was an author of numerous memoirs on the geology of Russia, especially on coal and other mineral deposits of the country; and he wrote also some explanations
to accompany separate sheets of the geological map of Russia.
</item 27>

<item 28>
Mary Anning
After her death in 1847, her unusual life story attracted increasing interest. An uncredited author in All the Year Round, edited by Charles Dickens, wrote of
her in 1865 that ``(t) he carpenter's daughter has won a name for herself, and has deserved to win it. ''It has often been claimed that her story was the
inspiration for the 1908 tongue - twister`` She sells seashells on the seashore'' by Terry Sullivan. In 2010, one hundred and sixty - three years after her
death, the Royal Society included Anning in a list of the ten British women who have most influenced the history of science.
</item 28>

<item 29>
History of the internal combustion engine
Various scientists and engineers contributed to the development of internal combustion engines. In 1791 2, John Barber developed a turbine. In 1794 Thomas Mead
patented a gas engine. Also in 1794 Robert Street patented an internal combustion engine, which was also the first to use liquid fuel (gasoline), and built an
engine around that time. In 1798, John Stevens designed the first American internal combustion engine. In 1807, French engineers Nicéphore (who went on to
invent photography) and Claude Niépce ran a prototype internal combustion engine, using controlled dust explosions, the Pyréolophore. This engine powered a boat
on the Saône river, France. The same year, the Swiss engineer François Isaac de Rivaz built an internal combustion engine ignited by electric spark. In 1823,
Samuel Brown patented the first internal combustion engine to be applied industrially.
</item 29>

<item 30>
Marc H. Ellis
Marc H. Ellis (born 1952) is an American author, liberation theologian, and a retired University Professor of Jewish Studies, Professor of History and Director
of the Center for Jewish Studies at Baylor University. He is currently visiting professor of several international universities, including the University of
Innsbruck, Austria and the United Nations University for Peace, Costa Rica.
</item 30>

<item 31>
1980 eruption of Mount St. Helens
1980 eruption of Mt. St. Helens Photograph of the eruption column, May 18, 1980. Volcano Mount St. Helens Date May 18, 1980; 38 years ago (1980 - 05 - 18) Time
8: 32 am PDT Type Plinian, Peléan Location Skamania County, Washington, U.S. 46 ° 12 ′ 1 ''N 122 ° 11 ′ 12'' W ﻿ / ﻿ 46.20028 ° N 122.18667 ° W ﻿ / 46.20028; -
122.18667 VEI 5 Impact Approximately 57 deaths, about $1.1 billion in property damage; caused a partial collapse of the volcano's flank, deposited ash in 11
U.S. states and five Canadian provinces Map of eruption deposits
</item 31>

<item 32>
Charles Jurine
Charles Jurine (1751–1819) was a Swiss zoologist who, inspired by a letter by Lazzaro Spallanzani to the Geneva Natural History Society, set about showing that
bats used their ears to navigate. He corresponded with Spallanzani, who confirmed his findings but their work was largely ignored until the 20th century when
Donald Griffin and G. W. Pierce proposed echolocation.
</item 32>

<item 33>
Friedrich Hayek
Hayek's principal investigations in economics concerned capital, money, and the business cycle. Mises had earlier applied the concept of marginal utility to the
value of money in his Theory of Money and Credit (1912), in which he also proposed an explanation for "industrial fluctuations" based on the ideas of the old
British Currency School and of Swedish economist Knut Wicksell. Hayek used this body of work as a starting point for his own interpretation of the business
cycle, elaborating what later became known as the "Austrian Theory of the Business Cycle". Hayek spelled out the Austrian approach in more detail in his book,
published in 1929, an English translation of which appeared in 1933 as Monetary Theory and the Trade Cycle. There he argued for a monetary approach to the
origins of the cycle. In his Prices and Production (1931), Hayek argued that the business cycle resulted from the central bank's inflationary credit expansion
and its transmission over time, leading to a capital misallocation caused by the artificially low interest rates. Hayek claimed that "the past instability of
the market economy is the consequence of the exclusion of the most important regulator of the market mechanism, money, from itself being regulated by the market
process".
</item 33>

<item 34>
Vinko Dvořák
He studied mathematics and physics at the Charles University in Prague, and after graduating he became an assistant to professor Ernst Mach. After obtaining his
doctorate in Prague in 1873/1874 he came to Zagreb (at the time also part of Austria-Hungary) and founded the Physics Cabinet at the Faculty of Philosophy in
1875.
</item 34>

<item 35>
Hans Albert Einstein
Hans Albert Einstein ( ; May 14, 1904 – July 26, 1973) was a Swiss-American engineer and educator, the second child and first son of Albert Einstein and Mileva
Marić. Hans A. Einstein was a long-time professor of Hydraulic Engineering at the University of California, Berkeley.
</item 35>

<item 36>
Arthur's Seat
Like the rock on which Edinburgh Castle is built, it was formed by an extinct volcano system of Carboniferous age (lava samples have been dated at 341 to 335
million years old), which was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years), exposing rocky
crags to the west and leaving a tail of material swept to the east. This is how the Salisbury Crags formed and became basalt cliffs between Arthur's Seat and
the city centre. From some angles, Arthur's Seat resembles a lion couchant. Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.
</item 36>

<item 37>
Age of Enlightenment
The first significant work that expressed scientific theory and knowledge expressly for the laity, in the vernacular, and with the entertainment of readers in
mind, was Bernard de Fontenelle's Conversations on the Plurality of Worlds (1686). The book was produced specifically for women with an interest in scientific
writing and inspired a variety of similar works. These popular works were written in a discursive style, which was laid out much more clearly for the reader
than the complicated articles, treatises, and books published by the academies and scientists. Charles Leadbetter's Astronomy (1727) was advertised as "a Work
entirely New" that would include "short and easie  [sic] Rules and Astronomical Tables." The first French introduction to Newtonianism and the Principia was
Eléments de la philosophie de Newton, published by Voltaire in 1738. Émilie du Châtelet's translation of the Principia, published after her death in 1756, also
helped to spread Newton's theories beyond scientific academies and the university.
</item 37>

<item 38>
Nebular hypothesis
The nebular hypothesis is the most widely accepted model in the field of cosmogony to explain the formation and evolution of the Solar System (as well as other
planetary systems). It suggests that the Solar System formed from nebulous material. The theory was developed by Immanuel Kant and published in his Allgemeine
Naturgeschichte und Theorie des Himmels (``Universal Natural History and Theory of the Heavens ''), published in 1755. Originally applied to the Solar System,
the process of planetary system formation is now thought to be at work throughout the Universe. The widely accepted modern variant of the nebular hypothesis is
the solar nebular disk model (SNDM) or solar nebular model. It offered explanations for a variety of properties of the Solar System, including the nearly
circular and coplanar orbits of the planets, and their motion in the same direction as the Sun's rotation. Some elements of the original nebular hypothesis are
echoed in modern theories of planetary formation, but most elements have been superseded.
</item 38>

<item 39>
Sámuel Mikoviny
Sámuel Mikoviny (, ? – 23 March 1750) was a mathematician, engineer, cartographer, and professor. He was a leading representative of science and technology in
the 18th century Kingdom of Hungary and Habsburg Monarchy.
</item 39>

<item 40>
McCauley Mountain (Pennsylvania)
McCauley Mountain (also known as McAuley Mountain or McCauley's Mountain) is a mountain in Columbia County, Pennsylvania, in the United States. Its official
elevation is above sea level. The mountain is a synclinal mountain. Main rock formations on and near it include the Mauch Chunk Formation and the Pottsville
Formation. There are also coal deposits on it. The coal deposits were discovered in 1826 and mining of them began in the 1850s. However, coal mining on the east
side of the mountain proved to be a commercial failure. There are a number of ponds on the mountain, some of which were created during the mining. However,
others are natural vernal pools. Some of the ponds are surrounded by hemlocks and deciduous trees. Major streams near the mountain include Scotch Run, Beaver
Run, and Catawissa Creek. The mountain is named after Alexander McCauley, who settled there in 1774.
</item 40>

<item 41>
Gaston de Gerlache
Gaston de Gerlache was the son of Adrien de Gerlache and followed in the tracks of his father by leading the second Belgian expedition to Antarctica in
1957–1958, 60 years after his father led the 1897–1899 Belgian Antarctic Expedition with the ship Belgica.
</item 41>

<item 42>
Santorini
Post-Minoan eruptive activity is concentrated on the Kameni islands, in the centre of the lagoon. They have been formed since the Minoan eruption, and the first
of them broke the surface of the sea in 197 BC Nine subaerial eruptions are recorded in the historical record since that time, with the most recent ending in
1950.
</item 42>

<item 43>
Mantell Screes
The Mantell Screes () are a rock spur rising to about and bounded by screes (taluses), located northwest of Arkell Cirque on the north side of the Read
Mountains, Shackleton Range, Antarctica. The feature was photographed from the air by the U.S. Navy, 1967, and surveyed by the British Antarctic Survey,
1968–71. In association with the names of geologists grouped in this area, it was named by the UK Antarctic Place-Names Committee in 1971 after English surgeon
and geologist Gideon A. Mantell, known for his discovery of the iguanodon and three other fossil reptiles.
</item 43>

<item 44>
Augusto Graziani
Augusto Graziani (4 May 1933 – 5 January 2014) was an Italian economist, Professor in Political Economy at University la Sapienza, most known for his
contribution to monetary economics in founding monetary circuit theory.
</item 44>

<item 45>
Heliocentrism
Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was
opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC
by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of
scientific works of the Hellenistic Era.
</item 45>

<item 46>
Mark Lehner
Mark Lehner is an American archaeologist with more than 30 years of experience excavating in Egypt. He was born in North Dakota in 1950. His approach, as
director of Ancient Egypt Research Associates (AERA), is to conduct interdisciplinary archaeological investigation. Every excavated object is examined by
specialists to create an overall picture of an archaeological site—from the buildings down to the pollen spores. His international team currently runs the Giza
Plateau Mapping Project, excavating and mapping the ancient city of the builders of the Giza pyramid complex, which dates to the fourth dynasty of Egypt. He
discovered that Pyramid G1-a, one of the subsidiary pyramids of the Great Pyramid, belonged to Hetepheres I; it was originally thought to belong to Queen
Meritites I.
</item 46>

<item 47>
Imperialism
One key figure in the plans for what would come to be known as American Empire, was a geographer named Isiah Bowman. Bowman was the director of the American
Geographical Society in 1914. Three years later in 1917, he was appointed to then President Woodrow Wilson's inquiry in 1917. The inquiry was the idea of
President Wilson and the American delegation from the Paris Peace Conference. The point of this inquiry was to build a premise that would allow for U.S
authorship of a 'new world' which was to be characterized by geographical order. As a result of his role in the inquiry, Isiah Bowman would come to be known as
Wilson's geographer.
</item 47>

<item 48>
Henry Cavendish
Henry Cavendish was born on 10 October 1731 in Nice, where his family was living at the time. His mother was Lady Anne de Grey, fourth daughter of Henry Grey,
1st Duke of Kent, and his father was Lord Charles Cavendish, the third son of William Cavendish, 2nd Duke of Devonshire. The family traced its lineage across
eight centuries to Norman times, and was closely connected to many aristocratic families of Great Britain. Henry's mother died in 1733, three months after the
birth of her second son, Frederick, and shortly before Henry's second birthday, leaving Lord Charles Cavendish to bring up his two sons. Cavendish was styles as
"The Honourable Henry Cavendish".From the age of 11 Henry attended Newcome's School, a private school near London. At the age of 18 (on 24 November 1748) he
entered the University of Cambridge in St Peter's College, now known as Peterhouse, but left three years later on 23 February 1751 without taking a degree (at
the time, a common practice). He then lived with his father in London, where he soon had his own laboratory.
</item 48>

<item 49>
Alps
In the Miocene Epoch the mountains underwent severe erosion because of glaciation, which was noted in the mid-19th century by naturalist Louis Agassiz who
presented a paper proclaiming the Alps were covered in ice at various intervals—a theory he formed when studying rocks near his Neuchâtel home which he believed
originated to the west in the Bernese Oberland. Because of his work he came to be known as the "father of the ice-age concept" although other naturalists before
him put forth similar ideas.
</item 49>

<item 50>
Alfred North Whitehead
To put it another way, a thing or person is often seen as having a "defining essence" or a "core identity" that is unchanging, and describes what the thing or
person really is. In this way of thinking, things and people are seen as fundamentally the same through time, with any changes being qualitative and secondary
to their core identity (e.g. "Mark's hair has turned gray as he has gotten older, but he is still the same person"). But in Whitehead's cosmology, the only
fundamentally existent things are discrete "occasions of experience" that overlap one another in time and space, and jointly make up the enduring person or
thing. On the other hand, what ordinary thinking often regards as "the essence of a thing" or "the identity/core of a person" is an abstract generalization of
what is regarded as that person or thing's most important or salient features across time. Identities do not define people, people define identities. Everything
changes from moment to moment, and to think of anything as having an "enduring essence" misses the fact that "all things flow", though it is often a useful way
of speaking.
</item 50>

<item 51>
Karl Popper
In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University
College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the
Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to
become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific
method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he
remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last
months of her life; she died in November that year.
</item 51>

<item 52>
Abraham Maslow
Abraham Harold Maslow (/ ˈmæzloʊ /; April 1, 1908 -- June 8, 1970) was an American psychologist who was best known for creating Maslow's hierarchy of needs, a
theory of psychological health predicated on fulfilling innate human needs in priority, culminating in self - actualization. Maslow was a psychology professor
at Alliant International University, Brandeis University, Brooklyn College, New School for Social Research, and Columbia University. He stressed the importance
of focusing on the positive qualities in people, as opposed to treating them as a ``bag of symptoms. ''A Review of General Psychology survey, published in 2002,
ranked Maslow as the tenth most cited psychologist of the 20th century.
</item 52>

<item 53>
Imperial College London
The Royal School of Mines was established by Sir Henry de la Beche in 1851, developing from the Museum of Economic Geology, a collection of minerals, maps and
mining equipment. He created a school which laid the foundations for the teaching of science in the country, and which has its legacy today at Imperial. Prince
Albert was a patron and supporter of the later developments in science teaching, which led to the Royal College of Chemistry becoming part of the Royal School
of Mines, to the creation of the Royal College of Science and eventually to these institutions becoming part of his plan for South Kensington being an
educational region.
</item 53>

<item 54>
History of science
Seismology: To better prepare for calamities, Zhang Heng invented a seismometer in 132 CE which provided instant alert to authorities in the capital Luoyang
that an earthquake had occurred in a location indicated by a specific cardinal or ordinal direction. Although no tremors could be felt in the capital when Zhang
told the court that an earthquake had just occurred in the northwest, a message came soon afterwards that an earthquake had indeed struck 400 km (248 mi) to 500
km (310 mi) northwest of Luoyang (in what is now modern Gansu). Zhang called his device the 'instrument for measuring the seasonal winds and the movements of
the Earth' (Houfeng didong yi 候风地动仪), so-named because he and others thought that earthquakes were most likely caused by the enormous compression of trapped
air. See Zhang's seismometer for further details.
</item 54>

<item 55>
Joseph Smith
Joseph Smith Jr. (December 23, 1805 -- June 27, 1844) was an American religious leader and founder of Mormonism and the Latter Day Saint movement. When he was
twenty - four, Smith published the Book of Mormon. By the time of his death fourteen years later, he had attracted tens of thousands of followers and founded a
religious culture that continues to the present.
</item 55>

<item 56>
Morgan Crofton
Morgan Crofton (1826, Dublin, Ireland – 1915, Brighton, England) was an Irish mathematician who contributed to the field of geometric probability theory. He
also worked with James Joseph Sylvester and contributed an article on probability to the 9th edition of the Encyclopædia Britannica. Crofton's formula is named
in his honour.
</item 56>

<item 57>
Volcano
Scientists usually consider a volcano to be erupting or likely to erupt if it is currently erupting, or showing signs of unrest such as unusual earthquake
activity or significant new gas emissions. Most scientists consider a volcano active if it has erupted in the last 10,000 years (Holocene times) -- the
Smithsonian Global Volcanism Program uses this definition of active. Most volcanoes are situated on the Pacific Ring of Fire. An estimated 500 million people
live near active volcanoes.
</item 57>

<item 58>
History of science
Indian astronomer and mathematician Aryabhata (476-550), in his Aryabhatiya (499) introduced a number of trigonometric functions (including sine, versine,
cosine and inverse sine), trigonometric tables, and techniques and algorithms of algebra. In 628 AD, Brahmagupta suggested that gravity was a force of
attraction. He also lucidly explained the use of zero as both a placeholder and a decimal digit, along with the Hindu-Arabic numeral system now used universally
throughout the world. Arabic translations of the two astronomers' texts were soon available in the Islamic world, introducing what would become Arabic numerals
to the Islamic World by the 9th century. During the 14th–16th centuries, the Kerala school of astronomy and mathematics made significant advances in astronomy
and especially mathematics, including fields such as trigonometry and analysis. In particular, Madhava of Sangamagrama is considered the "founder of
mathematical analysis".
</item 58>

<item 59>
Magnetic field
Three discoveries challenged this foundation of magnetism, though. First, in 1819, Hans Christian Ørsted discovered that an electric current generates a
magnetic field encircling it. Then in 1820, André - Marie Ampère showed that parallel wires with currents attract one another if the currents are in the same
direction and repel if they are in opposite directions. Finally, Jean - Baptiste Biot and Félix Savart discovered the Biot -- Savart law in 1820, which
correctly predicts the magnetic field around any current - carrying wire.
</item 59>

<item 60>
Beringer's Lying Stones
Beringer's Lying Stones ("Lügensteine") are pieces of limestone carved into the shape of various animals, discovered in 1725 by Professor Johann Bartholomeus
Adam Beringer, Dean of the Faculty of Medicine at the University of Würzburg. Beringer believed them to be fossils, and because some of them also bore the name
of God in Hebrew, suggested that they might be of divine origin. In fact, he was the victim of a hoax, perpetrated on him by his colleagues ex-Jesuit J. Ignatz
Roderick, Professor of Geography and Mathematics, and Johann Georg von Eckhart, privy counselor and university librarian. Upon discovering the truth, Beringer
took his hoaxers to court, and the scandal that followed left all three of them in disgrace.
</item 60>

<item 61>
Oxygen
Planetary geologists have measured different abundances of oxygen isotopes in samples from the Earth, the Moon, Mars, and meteorites, but were long unable to
obtain reference values for the isotope ratios in the Sun, believed to be the same as those of the primordial solar nebula. Analysis of a silicon wafer exposed
to the solar wind in space and returned by the crashed Genesis spacecraft has shown that the Sun has a higher proportion of oxygen-16 than does the Earth. The
measurement implies that an unknown process depleted oxygen-16 from the Sun's disk of protoplanetary material prior to the coalescence of dust grains that
formed the Earth.
</item 61>

<item 62>
Giovanni Battista Caviglia
Giovanni Battista Caviglia (1770 in Genoa – September 7, 1845 in Paris) was an explorer, navigator and Italian Egyptologist. He was one of the pioneers of
Egyptian archeology of his time. He was influential in the excavation of the Sphinx of Giza near Cairo.
</item 62>

<item 63>
Muslim world
Other influential Muslim philosophers include al-Jahiz, a pioneer in evolutionary thought; Ibn al-Haytham (Alhazen), a pioneer of phenomenology and the
philosophy of science and a critic of Aristotelian natural philosophy and Aristotle's concept of place (topos); Al-Biruni, a critic of Aristotelian natural
philosophy; Ibn Tufail and Ibn al-Nafis, pioneers of the philosophical novel; Shahab al-Din Suhrawardi, founder of Illuminationist philosophy; Fakhr al-Din
al-Razi, a critic of Aristotelian logic and a pioneer of inductive logic; and Ibn Khaldun, a pioneer in the philosophy of history.
</item 63>

<item 64>
Pavonis Mons
Pavonis Mons (Latin for "peacock mountain") is a large shield volcano located in the Tharsis region of the planet Mars. It is the middle member of a chain of
three volcanic mountains (collectively known as the Tharsis Montes) that straddle the Martian equator between longitudes 235°E and 259°E. The volcano was
discovered by the Mariner 9 spacecraft in 1971, and was originally called Middle Spot. Its name formally became Pavonis Mons in 1973. The equatorial location of
its peak and its height make it the ideal terminus for a space elevator, and it has often been proposed as a space elevator location, especially in science
fiction.
</item 64>

<item 65>
Francisco de Orellana
Francisco de Orellana (; 1511 – November 1546) was a Spanish explorer and conquistador. He completed the first known navigation of the entire length of the
Amazon River, which initially was named "Rio de Orellana." He also founded the city of Guayaquil in what is now Ecuador.
</item 65>

<item 66>
King Arthur
The historical basis for the King Arthur legend has long been debated by scholars. One school of thought, citing entries in the Historia Brittonum (History of
the Britons) and Annales Cambriae (Welsh Annals), sees Arthur as a genuine historical figure, a Romano - British leader who fought against the invading Anglo -
Saxons some time in the late 5th to early 6th century. The Historia Brittonum, a 9th - century Latin historical compilation attributed in some late manuscripts
to a Welsh cleric called Nennius, contains the first datable mention of King Arthur, listing twelve battles that Arthur fought. These culminate in the Battle of
Badon, where he is said to have single - handedly killed 960 men. Recent studies, however, question the reliability of the Historia Brittonum.
</item 66>

<item 67>
Physics of the Future
Physics of the Future: How Science Will Shape Human Destiny and Our Daily Lives by the Year 2100 is a 2011 book by theoretical physicist Michio Kaku, author of
"Hyperspace" and "Physics of the Impossible". In it Kaku speculates about possible future technological development over the next 100 years. He interviews
notable scientists about their fields of research and lays out his vision of coming developments in medicine, computing, artificial intelligence,
nanotechnology, and energy production. The book was on the New York Times Bestseller List for five weeks.
</item 67>

<item 68>
Is Genesis History?
Del Tackett, the creator of Focus on the Family's ``The Truth Project '', narrates the film. The goal of Is Genesis History? is to make`` a positive case that
the Bible is historically reliable'' through looking at the differing views of and questions concerning the origin of Earth, the universe, and man. Interviewing
thirteen creation scientists, the narrator of the film argues that Genesis does portray real historical events. Other speakers include George Grant, Paul
Nelson, Douglas Petrovich, Marcus R. Ross, Andrew A. Snelling, and Kurt Wise.
</item 68>

<item 69>
Mount Macelwane
Mount Macelwane () is the highest peak in the eastern part of the Nash Hills of Antarctica. The peak was positioned by the U.S. Ellsworth–Byrd Traverse Party on
December 14, 1958, and named for Reverend James B. Macelwane, S.J., first chairman of the Technical Panel for Seismology and Gravity of the U.S. National
Committee for the International Geophysical Year, as set up by the National Academy of Sciences. It lies within the Chilean Antarctic Territory.
</item 69>

<item 70>
Ernest G. McClain
Ernest Glenn McClain (August 6, 1918 Massillon, Ohio - April 25, 2014 Washington, DC) was professor emeritus of music at Brooklyn College. McClain is known for
his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical
texts. His writings offer a musical-mathematical explanation of crucial passages in texts of world literature, including the Bible, the Rig Veda, the Egyptian
Book of the Dead, and Plato. All of these passages deal with numbers that he claimed had either been ignored or misinterpreted throughout the centuries.
McClain's explanation is based on the meanings of these numbers within the context of the quadrivium, the four ancient mathematical disciplines of arithmetic,
music, geometry and astronomy. His discovery of identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and
Greece, suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe. His work provides
much of the missing mathematical detail for what scholars often call the Music of the Spheres.
</item 70>

<item 71>
Mollhausen Mountains
The Mollhausen Mountains are found in the Mojave Desert of California in the United States. The small range is found south of Interstate 15 southwest of the
town of Baker. The mountains are located at the northwestern edge of the Devils Playground and south of the Soda Mountains.
</item 71>

<item 72>
Francisco de Eliza
Francisco de Eliza y Reventa (1759 – February 19, 1825) was a Spanish naval officer, navigator, and explorer. He is remembered mainly for his work in the
Pacific Northwest. He was the commandant of the Spanish post in Nootka Sound on Vancouver Island, and led or dispatched several exploration voyages in the
region, including the Strait of Juan de Fuca and the Strait of Georgia.
</item 72>

<item 73>
West Mountains
The West Mountains are a mountain range in the U.S. state of Idaho, spanning part of Boise and Payette national forests.
</item 73>

<item 74>
Age of Enlightenment
Though much of Enlightenment political thought was dominated by social contract theorists, both David Hume and Adam Ferguson criticized this camp. Hume's essay
Of the Original Contract argues that governments derived from consent are rarely seen, and civil government is grounded in a ruler's habitual authority and
force. It is precisely because of the ruler's authority over-and-against the subject, that the subject tacitly consents; Hume says that the subjects would
"never imagine that their consent made him sovereign", rather the authority did so. Similarly, Ferguson did not believe citizens built the state, rather
polities grew out of social development. In his 1767 An Essay on the History of Civil Society, Ferguson uses the four stages of progress, a theory that was very
popular in Scotland at the time, to explain how humans advance from a hunting and gathering society to a commercial and civil society without "signing" a social
contract.
</item 74>

<item 75>
Albert Eichhorn
Karl Albert August Ludwig Eichhorn (1 October 1856, Garlstorf – 3 August 1926, Braunschweig) was a German Protestant theologian. He was the author of "Das
Abendmahl im Neuen Testament" and one of the founders of the history of religions school, an approach that sought to understand all religions, including
Christianity and Judaism, as socio-cultural phenomena that developed in comparable ways. His pioneering work on the role of the contemporary needs, beliefs, and
culture that shaped the New Testament reports of the Last Supper argued that this early Christian sacramental meal reflected the influence of Near Eastern
gnostic ideas.
</item 75>

<item 76>
Age of Enlightenment
In the mid-18th century, Paris became the center of an explosion of philosophic and scientific activity challenging traditional doctrines and dogmas. The
philosophic movement was led by Voltaire and Jean-Jacques Rousseau, who argued for a society based upon reason rather than faith and Catholic doctrine, for a
new civil order based on natural law, and for science based on experiments and observation. The political philosopher Montesquieu introduced the idea of a
separation of powers in a government, a concept which was enthusiastically adopted by the authors of the United States Constitution. While the Philosophes of
the French Enlightenment were not revolutionaries, and many were members of the nobility, their ideas played an important part in undermining the legitimacy of
the Old Regime and shaping the French Revolution.
</item 76>

<item 77>
Thomas Karsten
Raised in a well-educated family, young Thomas Karsten developed progressive and liberal ideas. His father was a professor in philosophy and a university
vice-chancellor, while his sister was the first woman in the Netherlands to study chemistry. Thomas Karsten enrolled at the Delft Polytechnische School
(precursor of the Delft University of Technology) in the Netherlands and initially studied mechanical engineering, before changing to structural engineering
following major institutional reforms to the school. Karsten was not among the leaders in his study, but he graduated from a faculty that had only produced
between 3 and 10 graduates until 1920.
</item 77>

<item 78>
History of The Church of Jesus Christ of Latter-day Saints
The Church of Jesus Christ of Latter - day Saints traces its origins to western New York, where Joseph Smith, founder of the Latter Day Saint movement, was
raised. Joseph Smith gained a small following in the late 1820s as he was dictating the Book of Mormon, which he said was a translation of words found on a set
of ``golden plates ''that had been buried near his home in western New York by an indigenous American prophet. On April 6, 1830, in western New York, Smith
organized the religion's first legal church entity, the Church of Christ. The church rapidly gained a following, who viewed Smith as their prophet. The main
body of the church moved first to Kirtland, Ohio in the early 1830s, then to Missouri in 1838, where the 1838 Mormon War with other Missouri settlers ensued,
culminating in adherents being expelled from the state under Missouri Executive Order 44 signed by the governor of Missouri. After Missouri, Smith built the
city of Nauvoo, Illinois, near which Smith was killed.
</item 78>

<item 79>
Neptune
An alternative concept is that they formed closer to the Sun, where the matter density was higher, and then subsequently migrated to their current orbits after
the removal of the gaseous protoplanetary disc. This hypothesis of migration after formation is favoured, due to its ability to better explain the occupancy of
the populations of small objects observed in the trans-Neptunian region. The current most widely accepted explanation of the details of this hypothesis is known
as the Nice model, which explores the effect of a migrating Neptune and the other giant planets on the structure of the Kuiper belt.
</item 79>

<item 80>
Idealism
J. M. E. McTaggart of Cambridge University, argued that minds alone exist and only relate to each other through love. Space, time and material objects are
unreal. In The Unreality of Time he argued that time is an illusion because it is impossible to produce a coherent account of a sequence of events. The Nature
of Existence (1927) contained his arguments that space, time, and matter cannot possibly be real. In his Studies in Hegelian Cosmology (Cambridge, 1901, p196)
he declared that metaphysics are not relevant to social and political action. McTaggart "thought that Hegel was wrong in supposing that metaphysics could show
that the state is more than a means to the good of the individuals who compose it". For McTaggart "philosophy can give us very little, if any, guidance in
action... Why should a Hegelian citizen be surprised that his belief as to the organic nature of the Absolute does not help him in deciding how to vote? Would a
Hegelian engineer be reasonable in expecting that his belief that all matter is spirit should help him in planning a bridge?
</item 80>

<item 81>
Robert Herman
Robert Herman (August 29, 1914 – February 13, 1997) was a United States scientist, best known for his work with Ralph Alpher in 1948-50, on estimating the
temperature of cosmic microwave background radiation from the Big Bang explosion.
</item 81>

<item 82>
A. Carl Helmholz
Helmholz was born in Evanston, Illinois on May 24, 1915. He attended the Shattuck School military academy in Faribault, Minnesota, following which he went to
Harvard University for his undergraduate education. In 1936, Helmholz won a fellowship to study at the Cambridge University for one year. On the advice of his
family neighbour and future Nobel laureate Luis Alvarez, Helmolz moved to the University of California, Berkeley for his graduate education.
</item 82>

<item 83>
Muslim world
Yet another influential philosopher who had an influence on modern philosophy was Ibn Tufail. His philosophical novel, Hayy ibn Yaqdha, translated into Latin as
Philosophus Autodidactus in 1671, developed the themes of empiricism, tabula rasa, nature versus nurture, condition of possibility, materialism, and Molyneux's
problem. European scholars and writers influenced by this novel include John Locke, Gottfried Leibniz, Melchisédech Thévenot, John Wallis, Christiaan Huygens,
George Keith, Robert Barclay, the Quakers, and Samuel Hartlib.
</item 83>

<item 84>
Sedimentary rock
Sedimentary rocks are types of rock that are formed by the deposition and subsequent cementation of that material at the Earth's surface and within bodies of
water. Sedimentation is the collective name for processes that cause mineral or organic particles (detritus) to settle in place. The particles that form a
sedimentary rock by accumulating are called sediment. Before being deposited, the sediment was formed by weathering and erosion from the source area, and then
transported to the place of deposition by water, wind, ice, mass movement or glaciers, which are called agents of denudation. Sedimentation may also occur as
minerals precipitate from water solution or shells of aquatic creatures settle out of suspension.
</item 84>

<item 85>
Empiricism
In the 12th century CE the Andalusian Muslim philosopher and novelist Abu Bakr Ibn Tufail (known as "Abubacer" or "Ebn Tophail" in the West) included the theory
of tabula rasa as a thought experiment in his Arabic philosophical novel, Hayy ibn Yaqdhan in which he depicted the development of the mind of a feral child
"from a tabula rasa to that of an adult, in complete isolation from society" on a desert island, through experience alone. The Latin translation of his
philosophical novel, entitled Philosophus Autodidactus, published by Edward Pococke the Younger in 1671, had an influence on John Locke's formulation of tabula
rasa in An Essay Concerning Human Understanding.
</item 85>

<item 86>
2008 Sichuan earthquake
As a result of the magnitude 7.9 earthquake and the many strong aftershocks, many rivers became blocked by large landslides, which resulted in the formation of
"quake lakes" behind the blockages; these massive amounts of water were pooling up at a very high rate behind the natural landslide dams and it was feared that
the blockages would eventually crumble under the weight of the ever-increasing water mass, potentially endangering the lives of millions of people living
downstream. As of May 27, 2008, 34 lakes had formed due to earthquake debris blocking and damming rivers, and it was estimated that 28 of them were still of
potential danger to the local people. Entire villages had to be evacuated because of the resultant flooding.
</item 86>

<item 87>
Avicenna
Avicenna's astronomical writings had some influence on later writers, although in general his work could be considered less developed than Alhazen or Al-Biruni.
One important feature of his writing is that he considers mathematical astronomy as a separate discipline to astrology. He criticized Aristotle's view of the
stars receiving their light from the Sun, stating that the stars are self-luminous, and believed that the planets are also self-luminous. He claimed to have
observed Venus as a spot on the Sun. This is possible, as there was a transit on May 24, 1032, but Avicenna did not give the date of his observation, and modern
scholars have questioned whether he could have observed the transit from his location at that time; he may have mistaken a sunspot for Venus. He used his
transit observation to help establish that Venus was, at least sometimes, below the Sun in Ptolemaic cosmology, i.e. the sphere of Venus comes before the sphere
of the Sun when moving out from the Earth in the prevailing geocentric model.
</item 87>

<item 88>
Oldest people
Rank Name Sex Birth date Death date Age Place of death or residence Jeanne Calment 21 February 1875 4 August 1997 122 years, 164 days France Sarah Knauss 24
September 1880 30 December 1999 119 years, 97 days United States Lucy Hannah 16 July 1875 21 March 1993 117 years, 248 days United States Marie - Louise
Meilleur 29 August 1880 16 April 1998 117 years, 230 days Canada 5 Violet Brown 10 March 1900 15 September 2017 117 years, 189 days Jamaica 6 Emma Morano 29
November 1899 15 April 2017 117 years, 137 days Italy 7 Nabi Tajima 4 August 1900 Living 7004428270000000000 ♠ 117 years, 93 days Japan 8 Misao Okawa 5 March
1898 1 April 2015 117 years, 27 days Japan 9 María Capovilla 14 September 1889 27 August 2006 116 years,
</item 88>

<item 89>
Albert Tyler (biologist)
Tyler was born in Brooklyn, New York. He attended Columbia University majoring in chemistry. When he started graduate studies he took interest in the work of
Thomas Hunt Morgan. Morgan took Tyler, and several other graduate students and research fellows with him, to the California Institute of Technology when he was
hired to establish the new Division of Biology. Tyler completed his Ph.D. studies on reproductive biology and was appointed to the faculty at Caltech.
</item 89>

<item 90>
Nebular hypothesis
The birth of the modern widely accepted theory of planetary formation -- the solar nebular disk model (SNDM) -- can be traced to the Soviet astronomer Victor
Safronov. His 1969 book Evolution of the protoplanetary cloud and formation of the Earth and the planets, which was translated to English in 1972, had a long -
lasting effect on the way scientists think about the formation of the planets. In this book almost all major problems of the planetary formation process were
formulated and some of them solved. Safronov's ideas were further developed in the works of George Wetherill, who discovered runaway accretion. While originally
applied only to the Solar System, the SNDM was subsequently thought by theorists to be at work throughout the Universe; as of 1 December 2017 astronomers have
discovered 3,710 extrasolar planets in our galaxy.
</item 90>

<item 91>
Dalton Minimum
The Dalton Minimum was a period of low sunspot count, representing low solar activity, named after the English meteorologist John Dalton, lasting from about
1790 to 1830 or 1796 to 1820, corresponding to the period solar cycle 4 to solar cycle 7.
</item 91>

<item 92>
Geology
Some modern scholars, such as Fielding H. Garrison, are of the opinion that the origin of the science of geology can be traced to Persia after the Muslim
conquests had come to an end. Abu al-Rayhan al-Biruni (973–1048 CE) was one of the earliest Persian geologists, whose works included the earliest writings on
the geology of India, hypothesizing that the Indian subcontinent was once a sea. Drawing from Greek and Indian scientific literature that were not destroyed by
the Muslim conquests, the Persian scholar Ibn Sina (Avicenna, 981–1037) proposed detailed explanations for the formation of mountains, the origin of
earthquakes, and other topics central to modern geology, which provided an essential foundation for the later development of the science. In China, the polymath
Shen Kuo (1031–1095) formulated a hypothesis for the process of land formation: based on his observation of fossil animal shells in a geological stratum in a
mountain hundreds of miles from the ocean, he inferred that the land was formed by erosion of the mountains and by deposition of silt.
</item 92>

<item 93>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 93>

<item 94>
Mount Clarence King
Mount Clarence King, located in the Kings Canyon National Park, is named for Clarence King, who worked on the Whitney Survey, the first geological survey of
California. King later became the first chief of the United States Geological Survey.
</item 94>

<item 95>
Antarctica
Aristotle wrote in his book Meteorology about an Antarctic region in c. 350 B.C. Marinus of Tyre reportedly used the name in his unpreserved world map from the
2nd century A.D. The Roman authors Hyginus and Apuleius (1–2 centuries A.D.) used for the South Pole the romanized Greek name polus antarcticus, from which
derived the Old French pole antartike (modern pôle antarctique) attested in 1270, and from there the Middle English pol antartik in a 1391 technical treatise by
Geoffrey Chaucer (modern Antarctic Pole).
</item 95>

<item 96>
Antarctica
Meteorites from Antarctica are an important area of study of material formed early in the solar system; most are thought to come from asteroids, but some may
have originated on larger planets. The first meteorite was found in 1912, and named the Adelie Land meteorite. In 1969, a Japanese expedition discovered nine
meteorites. Most of these meteorites have fallen onto the ice sheet in the last million years. Motion of the ice sheet tends to concentrate the meteorites at
blocking locations such as mountain ranges, with wind erosion bringing them to the surface after centuries beneath accumulated snowfall. Compared with
meteorites collected in more temperate regions on Earth, the Antarctic meteorites are well-preserved.
</item 96>

<item 97>
Moritz Geiger
Moritz Geiger (Frankfurt, 26 June 1880 – Seal Harbor, Maine, 9 September 1937) was a German philosopher and a disciple of Edmund Husserl. He was a member of the
Munich phenomenological school. Beside phenomenology, he dedicated himself to psychology, epistemology and aesthetics.
</item 97>

<item 98>
Karl Popper
In 2004, philosopher and psychologist Michel ter Hark (Groningen, The Netherlands) published a book, called Popper, Otto Selz and the rise of evolutionary
epistemology, in which he claimed that Popper took some of his ideas from his tutor, the German psychologist Otto Selz. Selz never published his ideas, partly
because of the rise of Nazism, which forced him to quit his work in 1933, and the prohibition of referring to Selz' work. Popper, the historian of ideas and his
scholarship, is criticised in some academic quarters for his rejection of Plato, Hegel and Marx.
</item 98>

<item 99>
El Valle (volcano)
El Valle is a stratovolcano in central Panama and is the easternmost volcano along the Central American Volcanic Arc which has been formed by the subduction of
the Nazca Plate below Central America. Some time prior to 200,000 years ago, the volcano underwent a huge eruption event that caused the top of the volcano to
collapse into the empty magma chamber below forming a large caldera. Several lava domes have developed inside the caldera since the collapse—forming Cerro
Pajita, Cerro Gaital and Cerro Caracoral peaks. Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama. But
radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
</item 99>

<item 100>
Olympus Mons
Olympus Mons (/ əˌlɪmpəs ˈmɒnz, oʊ -, - ˈmɒns /; Latin for Mount Olympus) is a very large shield volcano on the planet Mars. By one measure, it has a height of
nearly 22 km (13.6 mi or 72,000 ft). Olympus Mons stands about two and a half times as tall as Mount Everest's height above sea level. It is the tallest
mountain of all planets and other rounded bodies in the Solar System, and is the second tallest mountain in the Solar System overall, after Rheasilvia on the
Asteroid Vesta. It is the youngest of the large volcanoes on Mars, having formed during Mars's Hesperian Period. It is currently the largest volcano discovered
in the Solar System and had been known to astronomers since the late 19th century as the albedo feature Nix Olympica (Latin for ``Olympic Snow ''). Its
mountainous nature was suspected well before space probes confirmed its identity as a mountain.
</item 100>
=== END ITEM id=569ae57d7a8a7485 ===
