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

=== ITEM id=3aebd76d615c18af ===
Gold sentences and facts:
Sentence 0: In 1887, Heinrich Hertz discovered that electrodes illuminated with ultraviolet light create electric sparks more easily. In 1900, while studying black - body radiation, the German physicist Max Planck suggested that the energy carried by electromagnetic waves could only be released in ``packets ''of energy. In 1905, Albert Einstein published a paper advancing the hypothesis that light energy is carried in discrete quantized packets to explain experimental data from the photoelectric effect. This model contributed to the development of quantum mechanics. In 1914, Robert Millikan's experiment supported Einstein's model of the photoelectric effect. Einstein was awarded the Nobel Prize in 1921 for`` his discovery of the law of the photoelectric effect'', and Millikan was awarded the Nobel Prize in 1923 for ``his work on the elementary charge of electricity and on the photoelectric effect ''.
  Fact 0.0: In 1887, Heinrich Hertz discovered that electrodes illuminated with ultraviolet light create electric sparks more easily.
  Fact 0.1: In 1900, while studying black-body radiation, German physicist Max Planck suggested that the energy carried by electromagnetic waves could only be released in packets of energy.
  Fact 0.2: In 1905, Albert Einstein published a paper advancing the hypothesis that light energy is carried in discrete quantized packets.
  Fact 0.3: Albert Einstein's 1905 hypothesis was meant to explain experimental data from the photoelectric effect.
  Fact 0.4: Albert Einstein's quantized-packet model contributed to the development of quantum mechanics.
  Fact 0.5: In 1914, Robert Millikan's experiment supported Albert Einstein's model of the photoelectric effect.
  Fact 0.6: Albert Einstein was awarded the Nobel Prize in 1921 for his discovery of the law of the photoelectric effect.
  Fact 0.7: Robert Millikan was awarded the Nobel Prize in 1923 for his work on the elementary charge of electricity.
  Fact 0.8: Robert Millikan was awarded the Nobel Prize in 1923 for his work on the photoelectric effect.
Sentence 1: Evelyn Einstein (28 March 1941 – 13 April 2011) was the adopted daughter of Hans Albert Einstein, the son of Albert Einstein.
  Fact 1.0: Evelyn Einstein was born on 28 March 1941.
  Fact 1.1: Evelyn Einstein died on 13 April 2011.
  Fact 1.2: Evelyn Einstein was the adopted daughter of Hans Albert Einstein.
  Fact 1.3: Hans Albert Einstein was the son of Albert Einstein.

Retrieved items:
<item 1>
Magnetic field
Three discoveries challenged this foundation of magnetism, though. First, in 1819, Hans Christian Ørsted discovered that an electric current generates a
magnetic field encircling it. Then in 1820, André - Marie Ampère showed that parallel wires with currents attract one another if the currents are in the same
direction and repel if they are in opposite directions. Finally, Jean - Baptiste Biot and Félix Savart discovered the Biot -- Savart law in 1820, which
correctly predicts the magnetic field around any current - carrying wire.
</item 1>

<item 2>
Mach's principle
In theoretical physics, particularly in discussions of , Mach's principle (or Mach's conjecture) is the name given by Einstein to an imprecise hypothesis often
credited to the physicist and philosopher Ernst Mach. The idea is that the existence of absolute rotation (the distinction of local inertial frames vs. rotating
reference frames) is determined by the large-scale distribution of matter, as exemplified by this anecdote:
</item 2>

<item 3>
David Gardiner Tyler
David Gardiner Tyler (July 12, 1846 – September 5, 1927), was a U.S. Democratic Party politician and the ninth child and fourth son of John Tyler, the tenth
President of the United States.
</item 3>

<item 4>
Karl Popper
He worked in street construction for a short amount of time, but was unable to cope with the heavy labour. Continuing to attend university as a guest student,
he started an apprenticeship as cabinetmaker, which he completed as a journeyman. He was dreaming at that time of starting a daycare facility for children, for
which he assumed the ability to make furniture might be useful. After that he did voluntary service in one of psychoanalyst Alfred Adler's clinics for children.
In 1922, he did his matura by way of a second chance education and finally joined the University as an ordinary student. He completed his examination as an
elementary teacher in 1924 and started working at an after-school care club for socially endangered children. In 1925, he went to the newly founded
Pädagogisches Institut and continued studying philosophy and psychology. Around that time he started courting Josefine Anna Henninger, who later became his
wife.
</item 4>

<item 5>
Age of Enlightenment
Francesco Algarotti, writing for a growing female audience, published Il Newtonianism per le dame, which was a tremendously popular work and was translated from
Italian into English by Elizabeth Carter. A similar introduction to Newtonianism for women was produced by Henry Pembarton. His A View of Sir Isaac Newton's
Philosophy was published by subscription. Extant records of subscribers show that women from a wide range of social standings purchased the book, indicating the
growing number of scientifically inclined female readers among the middling class. During the Enlightenment, women also began producing popular scientific works
themselves. Sarah Trimmer wrote a successful natural history textbook for children titled The Easy Introduction to the Knowledge of Nature (1782), which was
published for many years after in eleven editions.
</item 5>

<item 6>
J. David Irwin
J. David Irwin (born August 9, 1939 in Minneapolis, Minnesota) is an American engineering educator and author of popular textbooks in electrical engineering and
related areas. He is the Earle C. Williams Eminent Scholar and former Electrical and Computer Engineering Department Head at Auburn University. Irwin is one of
the longest serving Department Heads of Electrical and Computer Engineering (ECE) in the world, having been appointed to lead the (then Electrical Engineering)
Department at Auburn in 1973. He had also served as President of the ECE honor society Eta Kappa Nu; President of the US National Electrical Engineering
Department Head Association; and President of two IEEE technical societies, on Industrial Electronics and on Education.
</item 6>

<item 7>
Paul Leo
Paul Leo was the youngest son of the Classical Philologist Friedrich Leo (1851-1914) and Cécile Leo née Hensel (1858-1928). Both parents came from families who
were assimilated German Jews, having converted to Lutheranism in the early 19th century. After the death of their father, the family lived in reduced
circumstances that were made worse by the Depression of the 1920s.
</item 7>

<item 8>
Photoelectric effect
In 1887, Heinrich Hertz discovered that electrodes illuminated with ultraviolet light create electric sparks more easily. In 1900, while studying black - body
radiation, the German physicist Max Planck suggested that the energy carried by electromagnetic waves could only be released in ``packets ''of energy. In 1905,
Albert Einstein published a paper advancing the hypothesis that light energy is carried in discrete quantized packets to explain experimental data from the
photoelectric effect. This model contributed to the development of quantum mechanics. In 1914, Robert Millikan's experiment supported Einstein's model of the
photoelectric effect. Einstein was awarded the Nobel Prize in 1921 for`` his discovery of the law of the photoelectric effect'', and Millikan was awarded the
Nobel Prize in 1923 for ``his work on the elementary charge of electricity and on the photoelectric effect ''.
</item 8>

<item 9>
James Watt
While working as an instrument maker at the University of Glasgow, Watt became interested in the technology of steam engines. He realised that contemporary
engine designs wasted a great deal of energy by repeatedly cooling and reheating the cylinder. Watt introduced a design enhancement, the separate condenser,
which avoided this waste of energy and radically improved the power, efficiency, and cost-effectiveness of steam engines. Eventually he adapted his engine to
produce rotary motion, greatly broadening its use beyond pumping water.
</item 9>

<item 10>
Cavendish Professor of Physics
The Cavendish Professorship is one of the senior faculty positions in physics at the University of Cambridge. It was founded on 9 February 1871 alongside the
famous Cavendish Laboratory, which was completed three years later. William Cavendish, 7th Duke of Devonshire endowed both the professorship and laboratory in
honor of his relative, chemist and physicist Henry Cavendish.
</item 10>

<item 11>
Nebular hypothesis
The birth of the modern widely accepted theory of planetary formation -- the solar nebular disk model (SNDM) -- can be traced to the Soviet astronomer Victor
Safronov. His 1969 book Evolution of the protoplanetary cloud and formation of the Earth and the planets, which was translated to English in 1972, had a long -
lasting effect on the way scientists think about the formation of the planets. In this book almost all major problems of the planetary formation process were
formulated and some of them solved. Safronov's ideas were further developed in the works of George Wetherill, who discovered runaway accretion. While originally
applied only to the Solar System, the SNDM was subsequently thought by theorists to be at work throughout the Universe; as of 1 December 2017 astronomers have
discovered 3,710 extrasolar planets in our galaxy.
</item 11>

<item 12>
Vladimir Veksler
Veksler's family moved from Zhitomir to Moscow in 1915. In 1931 he graduated from the Moscow Power Engineering Institute. He began working at the Lebedev
Physical Institute in 1936, and became involved in particle detector development and the study of cosmic rays. He participated in a number of expeditions to the
Pamir Mountains and to Mount Elbrus, which were devoted to the study of cosmic ray composition. In 1944, he began working in the field of accelerator physics,
where he became famous for the invention of the microtron, and the development of the synchrotron in independence to Edwin McMillan, pursuing the development of
modern particle accelerators.
</item 12>

<item 13>
Olbers' paradox
In astrophysics and physical cosmology, Olbers' paradox, named after the German astronomer Heinrich Wilhelm Olbers (1758–1840), also known as the "dark night
sky paradox", is the argument that the darkness of the night sky conflicts with the assumption of an infinite and eternal static universe. The darkness of the
night sky is one of the pieces of evidence for a dynamic universe, such as the Big Bang model. In the hypothetical case that the universe is static, homogeneous
at a large scale, and populated by an infinite number of stars, then any line of sight from Earth must end at the (very bright) surface of a star and hence the
night sky should be completely illuminated and very bright. This contradicts the observed darkness and non-uniformity of the night.
</item 13>

<item 14>
Gettler Boys
The Gettler Boys were a group of toxicologists who studied under or worked with Alexander Gettler, the "father of forensic toxicology in America." They included
Irving Sunshine, Arthur Tiber, Abraham Friereich and Henry Freimuth. Many Gettler Boys went on to become prominent toxicologists in their own right.
</item 14>

<item 15>
Joseph Fort Newton
He was born in Decatur, Texas, the son of a Baptist minister turned attorney. He attended Southern Baptist Seminary, and Harvard University. While at Harvard he
studied under William James. Newton held the honorary degrees of Doctor of Hebrew Literature (Coe College, 1912), Doctor of Divinity (Tufts University, 1919),
Doctor of Humane Letters (Hobart and William Smith Colleges, 1926), and Doctor of Laws (Temple University, 1929).
</item 15>

<item 16>
Albert Tyler (biologist)
Tyler was born in Brooklyn, New York. He attended Columbia University majoring in chemistry. When he started graduate studies he took interest in the work of
Thomas Hunt Morgan. Morgan took Tyler, and several other graduate students and research fellows with him, to the California Institute of Technology when he was
hired to establish the new Division of Biology. Tyler completed his Ph.D. studies on reproductive biology and was appointed to the faculty at Caltech.
</item 16>

<item 17>
Bruce Davidson (photographer)
Bruce Landon Davidson (born September 5, 1933) is an American photographer. He has been a member of the Magnum Photos agency since 1958. His photographs,
notably those taken in Harlem, New York City, have been widely exhibited and published. He is known for photographing communities usually hostile to outsiders.
</item 17>

<item 18>
Avicenna
Avicenna's astronomical writings had some influence on later writers, although in general his work could be considered less developed than Alhazen or Al-Biruni.
One important feature of his writing is that he considers mathematical astronomy as a separate discipline to astrology. He criticized Aristotle's view of the
stars receiving their light from the Sun, stating that the stars are self-luminous, and believed that the planets are also self-luminous. He claimed to have
observed Venus as a spot on the Sun. This is possible, as there was a transit on May 24, 1032, but Avicenna did not give the date of his observation, and modern
scholars have questioned whether he could have observed the transit from his location at that time; he may have mistaken a sunspot for Venus. He used his
transit observation to help establish that Venus was, at least sometimes, below the Sun in Ptolemaic cosmology, i.e. the sphere of Venus comes before the sphere
of the Sun when moving out from the Earth in the prevailing geocentric model.
</item 18>

<item 19>
Thomas Karsten
Raised in a well-educated family, young Thomas Karsten developed progressive and liberal ideas. His father was a professor in philosophy and a university
vice-chancellor, while his sister was the first woman in the Netherlands to study chemistry. Thomas Karsten enrolled at the Delft Polytechnische School
(precursor of the Delft University of Technology) in the Netherlands and initially studied mechanical engineering, before changing to structural engineering
following major institutional reforms to the school. Karsten was not among the leaders in his study, but he graduated from a faculty that had only produced
between 3 and 10 graduates until 1920.
</item 19>

<item 20>
Oxygen
Oxygen was discovered independently by Carl Wilhelm Scheele, in Uppsala, in 1773 or earlier, and Joseph Priestley in Wiltshire, in 1774, but Priestley is often
given priority because his work was published first. The name oxygen was coined in 1777 by Antoine Lavoisier, whose experiments with oxygen helped to discredit
the then-popular phlogiston theory of combustion and corrosion. Its name derives from the Greek roots ὀξύς oxys, "acid", literally "sharp", referring to the
sour taste of acids and -γενής -genes, "producer", literally "begetter", because at the time of naming, it was mistakenly thought that all acids required oxygen
in their composition. Common uses of oxygen includes the production cycle of steel, plastics and textiles, brazing, welding and cutting of steels and other
metals, rocket propellant, in oxygen therapy and life support systems in aircraft, submarines, spaceflight and diving.
</item 20>

<item 21>
Charles T. Kowal
Charles Thomas Kowal (November 8, 1940 – November 28, 2011) was an American astronomer known for his observations and discoveries in the Solar System. As a
staff astronomer at Caltech's Mount Wilson and Palomar Mountain observatories between 1961 and 1984, he found the first of a new class of Solar System objects,
the centaurs, discovered two moons of the planet Jupiter, and discovered or co-discovered a number of asteroids, comets and supernovae. He was awarded the James
Craig Watson Medal for his contributions to astronomy in 1979.
</item 21>

<item 22>
Frederick Winslow Taylor
Frederick Winslow Taylor Taylor circa 1900 March 20, 1856 (1856 - 03 - 20) Philadelphia, Pennsylvania, U.S. March 21, 1915 (1915 - 03 - 21) (aged 59)
Philadelphia, Pennsylvania, U.S. Cause of death Pneumonia Resting place West Laurel Hill Cemetery Bala Cynwyd, Pennsylvania, U.S. Nationality American Education
Phillips Exeter Academy Alma mater Stevens Institute of Technology (BS) Occupation Efficiency expert Management consultant Known for ``Father ''of the
Scientific management & Efficiency Movement, Father of Industrial Engineering Home town Germantown, Philadelphia, Pennsylvania Spouse (s) Louise M. Spooner
Children Kempton, Robert and Elizabeth (all adopted orphans) Parent (s) Franklin Taylor Emily Annette Winslow Awards Elliott Cresson Medal (1902)
</item 22>

<item 23>
Karl Popper
In 2004, philosopher and psychologist Michel ter Hark (Groningen, The Netherlands) published a book, called Popper, Otto Selz and the rise of evolutionary
epistemology, in which he claimed that Popper took some of his ideas from his tutor, the German psychologist Otto Selz. Selz never published his ideas, partly
because of the rise of Nazism, which forced him to quit his work in 1933, and the prohibition of referring to Selz' work. Popper, the historian of ideas and his
scholarship, is criticised in some academic quarters for his rejection of Plato, Hegel and Marx.
</item 23>

<item 24>
Friedrich Hayek
On his mother's side, Hayek was second cousin to the philosopher Ludwig Wittgenstein. His mother often played with Wittgenstein's sisters, and had known Ludwig
well. As a result of their family relationship, Hayek became one of the first to read Wittgenstein's Tractatus Logico-Philosophicus when the book was published
in its original German edition in 1921. Although Hayek met Wittgenstein on only a few occasions, Hayek said that Wittgenstein's philosophy and methods of
analysis had a profound influence on his own life and thought. In his later years, Hayek recalled a discussion of philosophy with Wittgenstein, when both were
officers during World War I. After Wittgenstein's death, Hayek had intended to write a biography of Wittgenstein and worked on collecting family materials; and
he later assisted biographers of Wittgenstein.
</item 24>

<item 25>
Empiricism
In the 12th century CE the Andalusian Muslim philosopher and novelist Abu Bakr Ibn Tufail (known as "Abubacer" or "Ebn Tophail" in the West) included the theory
of tabula rasa as a thought experiment in his Arabic philosophical novel, Hayy ibn Yaqdhan in which he depicted the development of the mind of a feral child
"from a tabula rasa to that of an adult, in complete isolation from society" on a desert island, through experience alone. The Latin translation of his
philosophical novel, entitled Philosophus Autodidactus, published by Edward Pococke the Younger in 1671, had an influence on John Locke's formulation of tabula
rasa in An Essay Concerning Human Understanding.
</item 25>

<item 26>
Solar energy
In the last two decades, photovoltaics (PV), also known as solar PV, has evolved from a pure niche market of small scale applications towards becoming a
mainstream electricity source. A solar cell is a device that converts light directly into electricity using the photoelectric effect. The first solar cell was
constructed by Charles Fritts in the 1880s. In 1931 a German engineer, Dr Bruno Lange, developed a photo cell using silver selenide in place of copper oxide.
Although the prototype selenium cells converted less than 1% of incident light into electricity, both Ernst Werner von Siemens and James Clerk Maxwell
recognized the importance of this discovery. Following the work of Russell Ohl in the 1940s, researchers Gerald Pearson, Calvin Fuller and Daryl Chapin created
the crystalline silicon solar cell in 1954. These early solar cells cost 286 USD/watt and reached efficiencies of 4.5–6%. By 2012 available efficiencies exceed
20% and the maximum efficiency of research photovoltaics is over 40%.
</item 26>

<item 27>
Charles A. Kraus
He was awarded several medals from the American Chemical Society, including the Priestley Medal in 1950. He was awarded the Franklin Medal in 1938, the Navy
Distinguished Public Service Award in 1948, and the Willard Gibbs Award in 1935.
</item 27>

<item 28>
Karl Popper
After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back
again to the United Kingdom in 1986, settling in Kenley, Surrey.
</item 28>

<item 29>
Photodiode
A photodiode is a p–n junction or PIN structure. When a photon of sufficient energy strikes the diode, it creates an electron–hole pair. This mechanism is also
known as the inner photoelectric effect. If the absorption occurs in the junction's depletion region, or one diffusion length away from it, these carriers are
swept from the junction by the built-in electric field of the depletion region. Thus holes move toward the anode, and electrons toward the cathode, and a
photocurrent is produced. The total current through the photodiode is the sum of the dark current (current that is generated in the absence of light) and the
photocurrent, so the dark current must be minimized to maximize the sensitivity of the device.To first order, for a given spectral distribution, the
photocurrent is linearly proportional to the irradiance.
</item 29>

<item 30>
Bruce Chadwick
Bruce Chadwick spent 23 years as a journalist with the New York Daily News before earning a doctorate in American history in 1994 at Rutgers University, where
he now teaches part-time. Bruce Chadwick is also known as the world’s greatest professor.
</item 30>

<item 31>
John Everett Millais
Sir John Everett Millais, 1st Baronet ( , ; 8 June 1829 – 13 August 1896) was an English painter and illustrator who was one of the founders of the
Pre-Raphaelite Brotherhood. He was a child prodigy who, aged eleven, became the youngest student to enter the Royal Academy Schools. The Pre-Raphaelite
Brotherhood was founded at his family home in London, at 83 Gower Street (now number 7). Millais became the most famous exponent of the style, his painting
"Christ in the House of His Parents" (1850) generating considerable controversy, and painting perhaps the embodiment of the school, "Ophelia", in 1850-51.
</item 31>

<item 32>
Vinko Dvořák
He studied mathematics and physics at the Charles University in Prague, and after graduating he became an assistant to professor Ernst Mach. After obtaining his
doctorate in Prague in 1873/1874 he came to Zagreb (at the time also part of Austria-Hungary) and founded the Physics Cabinet at the Faculty of Philosophy in
1875.
</item 32>

<item 33>
Henry Cavendish
Henry Cavendish was born on 10 October 1731 in Nice, where his family was living at the time. His mother was Lady Anne de Grey, fourth daughter of Henry Grey,
1st Duke of Kent, and his father was Lord Charles Cavendish, the third son of William Cavendish, 2nd Duke of Devonshire. The family traced its lineage across
eight centuries to Norman times, and was closely connected to many aristocratic families of Great Britain. Henry's mother died in 1733, three months after the
birth of her second son, Frederick, and shortly before Henry's second birthday, leaving Lord Charles Cavendish to bring up his two sons. Cavendish was styles as
"The Honourable Henry Cavendish".From the age of 11 Henry attended Newcome's School, a private school near London. At the age of 18 (on 24 November 1748) he
entered the University of Cambridge in St Peter's College, now known as Peterhouse, but left three years later on 23 February 1751 without taking a degree (at
the time, a common practice). He then lived with his father in London, where he soon had his own laboratory.
</item 33>

<item 34>
S. P. L. Sørensen
From 1901 to 1938 he was head of the prestigious Carlsberg Laboratory, Copenhagen. While working at the Carlsberg Laboratory he studied the effect of ion
concentration on proteins, and because the concentration of hydrogen ions was particularly important, he introduced the pH-scale as a simple way of expressing
it in 1909. The article in which he introduced the scale (using the notation pH) described two methods for measuring acidity which Sørensen and his students had
refined. The first method was based on electrodes, whereas the second involved comparing the colours of samples and a preselected set of indicators.
</item 34>

<item 35>
Narinder Singh Kapany
Narinder Singh Kapany (Punjabi: ਨਰਿੰਦਰ ਸਿੰਘ) (born 31 October 1926) is an Indian - born American physicist known for his work in fibre optics. He was named as
one of the seven 'Unsung Heroes' by Fortune in their 'Businessmen of the Century' issue (1999 - 11 - 22). He is also known as ``Father of Fiber Optics ''. The
term fibre optics was coined by Singh Kapany in 1956. He is a former IOFS officer.
</item 35>

<item 36>
History of the internal combustion engine
Various scientists and engineers contributed to the development of internal combustion engines. In 1791 2, John Barber developed a turbine. In 1794 Thomas Mead
patented a gas engine. Also in 1794 Robert Street patented an internal combustion engine, which was also the first to use liquid fuel (gasoline), and built an
engine around that time. In 1798, John Stevens designed the first American internal combustion engine. In 1807, French engineers Nicéphore (who went on to
invent photography) and Claude Niépce ran a prototype internal combustion engine, using controlled dust explosions, the Pyréolophore. This engine powered a boat
on the Saône river, France. The same year, the Swiss engineer François Isaac de Rivaz built an internal combustion engine ignited by electric spark. In 1823,
Samuel Brown patented the first internal combustion engine to be applied industrially.
</item 36>

<item 37>
Philip Child
Born in Hamilton, Ontario, the son of William Addison Child and Elizabeth Helen (Harvey) Child graduated from Ridley College, St. Catharines in 1915 and then
studied at Trinity College where he received a Bachelor of Arts degree after serving during World War I. He received a Bachelor of Arts degree from Christ's
College, Cambridge in 1921 and received a Master of Arts and Ph.D. from Harvard University. He was a journalist and taught for a time at the University of
British Columbia while writing several novels. In 1942, he became a professor at Trinity College eventually becoming Chancellor's Professor of English.
</item 37>

<item 38>
Physics of the Future
Physics of the Future: How Science Will Shape Human Destiny and Our Daily Lives by the Year 2100 is a 2011 book by theoretical physicist Michio Kaku, author of
"Hyperspace" and "Physics of the Impossible". In it Kaku speculates about possible future technological development over the next 100 years. He interviews
notable scientists about their fields of research and lays out his vision of coming developments in medicine, computing, artificial intelligence,
nanotechnology, and energy production. The book was on the New York Times Bestseller List for five weeks.
</item 38>

<item 39>
Evelyn Einstein
Evelyn Einstein (28 March 1941 – 13 April 2011) was the adopted daughter of Hans Albert Einstein, the son of Albert Einstein.
</item 39>

<item 40>
Hydrogen
The energy levels of hydrogen can be calculated fairly accurately using the Bohr model of the atom, which conceptualizes the electron as "orbiting" the proton
in analogy to the Earth's orbit of the Sun. However, the electromagnetic force attracts electrons and protons to one another, while planets and celestial
objects are attracted to each other by gravity. Because of the discretization of angular momentum postulated in early quantum mechanics by Bohr, the electron in
the Bohr model can only occupy certain allowed distances from the proton, and therefore only certain allowed energies.
</item 40>

<item 41>
The Miracle Child
The Miracle Child (French: L'enfant du miracle) is a 1932 French science fiction film based on a play of the same name by Robert Charvay and Paul Gavault. The
plot of the film centers around a widow named Blanche Montel who endeavours to find a man with whom to produce a child so that she can pretend that the child
was her late husband's and so inherit a fortune. In a scene which has been cited as particularly humorous, a few characters interrupt a Spiritualist séance and
are subsequently believed to be ghosts. Ginette Leclerc's minor role in "The Miracle Child" was one of her first acting roles in a long and successful career.
</item 41>

<item 42>
Age of Enlightenment
The first significant work that expressed scientific theory and knowledge expressly for the laity, in the vernacular, and with the entertainment of readers in
mind, was Bernard de Fontenelle's Conversations on the Plurality of Worlds (1686). The book was produced specifically for women with an interest in scientific
writing and inspired a variety of similar works. These popular works were written in a discursive style, which was laid out much more clearly for the reader
than the complicated articles, treatises, and books published by the academies and scientists. Charles Leadbetter's Astronomy (1727) was advertised as "a Work
entirely New" that would include "short and easie  [sic] Rules and Astronomical Tables." The first French introduction to Newtonianism and the Principia was
Eléments de la philosophie de Newton, published by Voltaire in 1738. Émilie du Châtelet's translation of the Principia, published after her death in 1756, also
helped to spread Newton's theories beyond scientific academies and the university.
</item 42>

<item 43>
A. Carl Helmholz
Helmholz was born in Evanston, Illinois on May 24, 1915. He attended the Shattuck School military academy in Faribault, Minnesota, following which he went to
Harvard University for his undergraduate education. In 1936, Helmholz won a fellowship to study at the Cambridge University for one year. On the advice of his
family neighbour and future Nobel laureate Luis Alvarez, Helmolz moved to the University of California, Berkeley for his graduate education.
</item 43>

<item 44>
Andrew Szanton
A 1985 graduate of Princeton University, Andrew Szanton worked for several years as an oral historian for the Smithsonian Institution before becoming an author.
It was through the Smithsonian that Szanton first encountered the Hungarian-American Eugene Wigner, a famously modest man who had always resisted entreaties to
write his memoirs. Reminded of his own mortality by the raft of old friends and colleagues dying, Dr. Wigner agreed to write his memoir, with Szanton assisting.
The result was "The Recollections of Eugene P. Wigner".
</item 44>

<item 45>
Henry F. Phillips
Henry Frank Phillips (June 4, 1889 -- April 13, 1958) was a U.S. businessman from Portland, Oregon. The Phillips - head (``crosshead '') screw and screwdriver
are named after him.
</item 45>

<item 46>
Planck constant
The photoelectric effect is the emission of electrons (called "photoelectrons") from a surface when light is shone on it. It was first observed by Alexandre
Edmond Becquerel in 1839, although credit is usually reserved for Heinrich Hertz, who published the first thorough investigation in 1887. Another particularly
thorough investigation was published by Philipp Lenard in 1902. Einstein's 1905 paper discussing the effect in terms of light quanta would earn him the Nobel
Prize in 1921, when his predictions had been confirmed by the experimental work of Robert Andrews Millikan. The Nobel committee awarded the prize for his work
on the photo-electric effect, rather than relativity, both because of a bias against purely theoretical physics not grounded in discovery or experiment, and
dissent amongst its members as to the actual proof that relativity was real.
</item 46>

<item 47>
Hans Albert Einstein
Hans Albert Einstein ( ; May 14, 1904 – July 26, 1973) was a Swiss-American engineer and educator, the second child and first son of Albert Einstein and Mileva
Marić. Hans A. Einstein was a long-time professor of Hydraulic Engineering at the University of California, Berkeley.
</item 47>

<item 48>
Ebenezer Child
Child was an American composer and compiler of sacred music in the early nineteenth century. He was also a farmer and town official in Vermont.
</item 48>

<item 49>
Robert Herman
Robert Herman (August 29, 1914 – February 13, 1997) was a United States scientist, best known for his work with Ralph Alpher in 1948-50, on estimating the
temperature of cosmic microwave background radiation from the Big Bang explosion.
</item 49>

<item 50>
Hydrogen
In 1671, Robert Boyle discovered and described the reaction between iron filings and dilute acids, which results in the production of hydrogen gas. In 1766,
Henry Cavendish was the first to recognize hydrogen gas as a discrete substance, by naming the gas from a metal-acid reaction "flammable air". He speculated
that "flammable air" was in fact identical to the hypothetical substance called "phlogiston" and further finding in 1781 that the gas produces water when
burned. He is usually given credit for its discovery as an element. In 1783, Antoine Lavoisier gave the element the name hydrogen (from the Greek ὑδρο- hydro
meaning "water" and -γενής genes meaning "creator") when he and Laplace reproduced Cavendish's finding that water is produced when hydrogen is burned.
</item 50>
=== END ITEM id=3aebd76d615c18af ===

=== ITEM id=1e3f967a8a58324a ===
Gold sentences and facts:
Sentence 0: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 0.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 0.1: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 0.2: Ibn Saud united the four regions into a single state through a series of conquests.
  Fact 0.3: Ibn Saud's conquests began in 1902 with the capture of Riyadh.
  Fact 0.4: Riyadh was the ancestral home of the House of Saud.
  Fact 0.5: Saudi Arabia has since been an absolute monarchy.
  Fact 0.6: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 0.7: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 0.8: The global spread of the Wahhabi movement is largely financed by the oil and gas trade.
  Fact 0.9: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 0.10: This name refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 0.11: Mecca and Medina are the two holiest places in Islam.
  Fact 0.12: As of 2013, the state of Saudi Arabia had a total population of 28.7 million.
  Fact 0.13: As of 2013, 20 million of the population were Saudi nationals.
  Fact 0.14: As of 2013, 8 million of the population were foreigners.
  Fact 0.15: As of 2017, the population of Saudi Arabia is 33 million.
  Fact 0.16: The official language of Saudi Arabia is Arabic.
Sentence 1: The World or The World Islands, (Arabic: جزر العالم; "Juzur al-Ālam") is an artificial archipelago of various small islands constructed in the rough shape of a world map, located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates. The World islands are composed mainly of sand dredged from Dubai's shallow coastal waters, and are one of several artificial island developments in Dubai. The World's developer is Nakheel Properties, and the project was originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai. The actual construction was done by two Dutch (joint venture) specialist companies, Van Oord and Boskalis. The same companies also created the Palm Jumeirah.
  Fact 1.0: The World (The World Islands, Arabic: Juzur al-Ālam) is an artificial archipelago of various small islands.
  Fact 1.1: The World islands are constructed in the rough shape of a world map.
  Fact 1.2: The World islands are located in the waters of the Persian Gulf, off the coast of Dubai, United Arab Emirates.
  Fact 1.3: The World islands are composed mainly of sand dredged from Dubai's shallow coastal waters.
  Fact 1.4: The World islands are one of several artificial island developments in Dubai.
  Fact 1.5: The World's developer is Nakheel Properties.
  Fact 1.6: The World project was originally conceived by Sheikh Mohammed bin Rashid Al Maktoum, the ruler of Dubai.
  Fact 1.7: The actual construction of The World was done by two Dutch (joint venture) specialist companies, Van Oord and Boskalis.
  Fact 1.8: Van Oord and Boskalis also created the Palm Jumeirah.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 2.3: The Kingdom of Saudi Arabia is north of Yemen.
  Fact 2.4: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 2.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 2.6: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 2.7: Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.8: Because the boundaries are undefined, the exact size of Saudi Arabia remains unknown.
  Fact 2.9: The Saudi government estimates the country's area at 2,217,949 square kilometres.
  Fact 2.10: Other reputable estimates of the country's area vary between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 2.11: Less than 1% of the total area of Saudi Arabia is suitable for cultivation.
  Fact 2.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل ‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally. The population of Israel was estimated in 2017 to be 8,777,580 people, of whom 74.7% were Jewish, 20.8% Arab and 4.5% others.
  Fact 3.0: Israel, officially the State of Israel, is a country in the Middle East.
  Fact 3.1: Israel is on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea.
  Fact 3.2: Israel has a land border with Lebanon to the north.
  Fact 3.3: Israel has a land border with Syria to the northeast.
  Fact 3.4: Israel has a land border with Jordan on the east.
  Fact 3.5: Israel has land borders with the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively.
  Fact 3.6: Israel has a land border with Egypt to the southwest.
  Fact 3.7: Israel contains geographically diverse features within its relatively small area.
  Fact 3.8: Israel's economy and technology center is Tel Aviv.
  Fact 3.9: Israel's seat of government and proclaimed capital is Jerusalem.
  Fact 3.10: The state's sovereignty over East Jerusalem is not recognised internationally.
  Fact 3.11: The population of Israel was estimated in 2017 to be 8,777,580 people.
  Fact 3.12: Of Israel's population, 74.7% were Jewish.
  Fact 3.13: Of Israel's population, 20.8% were Arab.
  Fact 3.14: Of Israel's population, 4.5% were others.

Retrieved items:
<item 1>
Israel
Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎
Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The
country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea.
</item 1>

<item 2>
Israel
After World War II, Britain found itself in intense conflict with the Jewish community over Jewish immigration limits, as well as continued conflict with the
Arab community over limit levels. The Haganah joined Irgun and Lehi in an armed struggle against British rule. At the same time, hundreds of thousands of Jewish
Holocaust survivors and refugees sought a new life far from their destroyed communities in Europe. The Yishuv attempted to bring these refugees to Palestine but
many were turned away or rounded up and placed in detention camps in Atlit and Cyprus by the British. Escalating violence culminated with the 1946 King David
Hotel bombing which Bruce Hoffman characterized as one of the "most lethal terrorist incidents of the twentieth century". In 1947, the British government
announced it would withdraw from Mandatory Palestine, stating it was unable to arrive at a solution acceptable to both Arabs and Jews.
</item 2>

<item 3>
Route 888 (Israel)
Route 888 is a north-south regional highway in northern Israel. It begins at Beit Tzida junction with Highway 87 and ends at Beit HaMekhes junction with Highway
91.
</item 3>

<item 4>
Israel
In 1260, control passed to the Mamluk sultans of Egypt. The country was located between the two centres of Mamluk power, Cairo and Damascus, and only saw some
development along the postal road connecting the two cities. Jerusalem, although left without the protection of any city walls since 1219, also saw a flurry of
new construction projects centred around the Al-Aqsa Mosque compound (the Temple Mount). In 1266 the Mamluk Sultan Baybars converted the Cave of the Patriarchs
in Hebron into an exclusive Islamic sanctuary and banned Christians and Jews from entering, which previously would be able to enter it for a fee. The ban
remained in place until Israel took control of the building in 1967.
</item 4>

<item 5>
Israel
It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of
Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It
contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the
self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally
unrecognized.[note 1]
</item 5>

<item 6>
Israel
With successive Persian rule, the region, divided between Syria-Coele province and later the autonomous Yehud Medinata, was gradually developing back into urban
society, largely dominated by Judeans. The Greek conquests largely skipped the region without any resistance or interest. Incorporated into Ptolemaic and
finally Seleucid Empires, the southern Levant was heavily hellenized, building the tensions between Judeans and Greeks. The conflict erupted in 167 BCE with the
Maccabean Revolt, which succeeded in establishing an independent Hasmonean Kingdom in Judah, which later expanded over much of modern Israel, as the Seleucids
gradually lost control in the region.
</item 6>

<item 7>
Israel
Temperatures in Israel vary widely, especially during the winter. Coastal areas, such as those of Tel Aviv and Haifa, have a typical Mediterranean climate with
cool, rainy winters and long, hot summers. The area of Beersheba and the Northern Negev has a semi-arid climate with hot summers, cool winters and fewer rainy
days than the Mediterranean climate. The Southern Negev and the Arava areas have desert climate with very hot and dry summers, and mild winters with few days of
rain. The highest temperature in the continent of Asia (54.0 °C or 129.2 °F) was recorded in 1942 at Tirat Zvi kibbutz in the northern Jordan river valley.
</item 7>

<item 8>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 8>

<item 9>
Israel
Since the existence of the earliest Jewish diaspora, many Jews have aspired to return to "Zion" and the "Land of Israel", though the amount of effort that
should be spent towards such an aim was a matter of dispute. The hopes and yearnings of Jews living in exile are an important theme of the Jewish belief system.
After the Jews were expelled from Spain in 1492, some communities settled in Palestine. During the 16th century, Jewish communities struck roots in the Four
Holy Cities—Jerusalem, Tiberias, Hebron, and Safed—and in 1697, Rabbi Yehuda Hachasid led a group of 1,500 Jews to Jerusalem. In the second half of the 18th
century, Eastern European opponents of Hasidism, known as the Perushim, settled in Palestine.
</item 9>

<item 10>
Israel
Israel (/ ˈɪzreɪəl /; Hebrew: יִשְׂרָאֵל ‎, Arabic: إِسْرَائِيل ‎), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל ‎, Arabic: دَوْلَة إِسْرَائِيل
‎), is a country in the Middle East, on the southeastern shore of the Mediterranean Sea and the northern shore of the Red Sea. It has land borders with Lebanon
to the north, Syria to the northeast, Jordan on the east, the Palestinian territories of the West Bank and Gaza Strip to the east and west, respectively, and
Egypt to the southwest. The country contains geographically diverse features within its relatively small area. Israel's economy and technology center is Tel
Aviv, while its seat of government and proclaimed capital is Jerusalem, although the state's sovereignty over East Jerusalem is not recognised internationally.
</item 10>
=== END ITEM id=1e3f967a8a58324a ===

=== ITEM id=b94e4cb29df64dde ===
Gold sentences and facts:
Sentence 0: The Umchabezi River is a tributary of the Mzingwane River in Beitbridge District and Gwanda District, Zimbabwe. The main dam on the river is Makado Dam, which supplies water for commercial irrigation.
  Fact 0.0: The Umchabezi River is a tributary of the Mzingwane River.
  Fact 0.1: The Umchabezi River is in Beitbridge District, Zimbabwe.
  Fact 0.2: The Umchabezi River is in Gwanda District, Zimbabwe.
  Fact 0.3: The main dam on the Umchabezi River is Makado Dam.
  Fact 0.4: Makado Dam supplies water for commercial irrigation.
Sentence 1: The Mzingwane River, formerly known Umzingwane River as or Umzingwani River is a major left-bank tributary of the Limpopo River in Zimbabwe. It rises near Fort Usher, Matobo District, south of Bulawayo and flows into the Limpopo River near Beitbridge, downstream of the mouth of the Shashe River and upstream of the mouth of the Bubye River.
  Fact 1.0: The Mzingwane River was formerly known as the Umzingwane River.
  Fact 1.1: The Mzingwane River was formerly known as the Umzingwani River.
  Fact 1.2: The Mzingwane River is a major left-bank tributary of the Limpopo River in Zimbabwe.
  Fact 1.3: The Mzingwane River rises near Fort Usher, Matobo District, south of Bulawayo.
  Fact 1.4: The Mzingwane River flows into the Limpopo River near Beitbridge.
  Fact 1.5: The Mzingwane River's mouth into the Limpopo is downstream of the mouth of the Shashe River.
  Fact 1.6: The Mzingwane River's mouth into the Limpopo is upstream of the mouth of the Bubye River.

Retrieved items:
<item 1>
Munyonyo
Munyonyo is an area on the northern shores of Lake Victoria and part of the metropolitan area of Kampala, in Makindye Division. Kampala is the capital and
largest city of Uganda.
</item 1>

<item 2>
Visherka River
Visherka River () is a river in Perm Krai, Russia, a right tributary of the Kolva River. It is long, and its drainage basin covers . It flows out of lake
Chusovskoe in the north of the Cherdynsky District near its border with the Komi Republic. Its mouth is upstream of the uninhabited village of Bogatyryovo, from
the mouth of the Kolva River. Its most significant tributaries are:
</item 2>

<item 3>
Imbaba Bridge
The Imbaba Bridge is a major railway bridge located in Cairo, Egypt across the Nile River. It is located about 935 kilometers downstream from Aswan Dam. Imbaba
Bridge is currently the only railway bridge across the Nile in Cairo. The current version of the bridge was built between 1912 and 1924 by the Belgian firm
Baume-Marpent.
</item 3>

<item 4>
Nile
The source of the Nile is sometimes considered to be Lake Victoria, but the lake has feeder rivers of considerable size. The Kagera River, which flows into Lake
Victoria near the Tanzanian town of Bukoba, is the longest feeder, although sources do not agree on which is the longest tributary of the Kagera and hence the
most distant source of the Nile itself. It is either the Ruvyironza, which emerges in Bururi Province, Burundi, or the Nyabarongo, which flows from Nyungwe
Forest in Rwanda. The two feeder rivers meet near Rusumo Falls on the Rwanda - Tanzania border.
</item 4>

<item 5>
Congo River
The sources of the Congo are in the highlands and mountains of the East African Rift, as well as Lake Tanganyika and Lake Mweru, which feed the Lualaba River,
which then becomes the Congo below Boyoma Falls. The Chambeshi River in Zambia is generally taken as the source of the Congo in line with the accepted practice
worldwide of using the longest tributary, as with the Nile River.
</item 5>

<item 6>
Mississippi River
The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system.
Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320
miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S.
states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the
world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas,
Mississippi, and Louisiana.
</item 6>

<item 7>
Nambucca River
Nambucca River rises below Killiekrankie Mountain on the Dorrigo Plateau, part of the Great Dividing Range, and flows generally east southeast, joined by four
tributaries including Taylors Arm, before reaching its mouth at the Tasman Sea of the South Pacific Ocean, at Nambucca Heads. The river descends over its
course; adjacent to the towns of Bowraville, Macksville and Nambucca Heads.
</item 7>

<item 8>
Umchabezi River
The Umchabezi River is a tributary of the Mzingwane River in Beitbridge District and Gwanda District, Zimbabwe. The main dam on the river is Makado Dam, which
supplies water for commercial irrigation.
</item 8>

<item 9>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 9>

<item 10>
Nile
The Nile (Arabic: النيل‎, written as al-Nīl; pronounced as an-Nīl) is a major north-flowing river in northeastern Africa, and is the longest river in Africa and
the disputed longest river in the world (Brazilian government claims that the Amazon River is longer than the Nile). The Nile, which is about 6,650 km (4,130
mi) long, is an "international" river as its drainage basin covers eleven countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the
Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.The river
Nile has two major tributaries, the White Nile and Blue Nile. The White Nile is considered to be the headwaters and primary stream of the Nile itself. The Blue
Nile, however, is the source of most of the water and silt. The White Nile is longer and rises in the Great Lakes region of central Africa, with the most
distant source still undetermined but located in either Rwanda or Burundi.
</item 10>

<item 11>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 11>

<item 12>
Swampy Plain River
Swampy Plain River (and in some places Swampy Plains River), a perennial stream that is part of the Murray catchment within the Murray–Darling basin, is located
in the Snowy Mountains bioregion of New South Wales, Australia.
</item 12>

<item 13>
Tomaga River
Tomaga River rises about northeast of Mogo Hill and flows generally southwest and then southeast, joined by one minor tributary, before reaching its mouth at
the Tasman Sea of the South Pacific Ocean at Mossy Point. The river descends over its course.
</item 13>

<item 14>
Lubigi
Lubigi is a swampy wetland on the northern and western outskirts of Kampala, the capital and largest city of Uganda.
</item 14>

<item 15>
Marira
Marira is a village in the rural areas of Shurugwi, Midlands Province, Zimbabwe, 25 km southeast of Shurugwi along the main road to Masvingo, Beit Bridge from
Gweru thereby linking it with main cities of Zimbabwe and other neighbouring countries in the region notably South Africa and Botswana. Of all the rural areas
in Shurugwi, this has been strategically located. The first people to stay here were settled by the white settlers from the British South Africa Company who
were coming from South Africa commonly known in the local language as "Majoni" after they were forcibly removed from their lands during the 19th century.
"Mujoni" was someone from Johannesburg which locally is shortened 'Joni' just like 'muzulu' for a Zulu speaking person, " for someone from Zambia etc. "Majoni"
when they are many.
</item 15>

<item 16>
Kiewa River
The river rises near Clover Power Station, on the slopes of Mount Bogong, the highest mountain in Victoria at . The main river is formed by the confluence of
the Kiewa River East branch and West Kiewa River. The Kiewa River flows generally north northwest, joined by eleven minor tributaries, towards its confluence
with the Murray River, southeast of Albury and east of Wodonga. The main river descends over its course, sedately through cleared farming country downstream of
Mount Beauty; while the West Kiewa River descends over its course, in near-pristine ash and peppermint forest country where the flow is swift, upstream of the
town of Mount Beauty.
</item 16>

<item 17>
Ishikari River
It originates from Mount Ishikari in the Daisetsuzan Volcanic Group and flows through Asahikawa and Sapporo. Major tributaries of the river include the
Chūbetsu, Uryū, Sorachi and Toyohira rivers. Until 40,000 years ago, it flowed into the Pacific Ocean near Tomakomai. Lava from the volcanic Shikotsu mountains
dammed the river and moved its mouth to the Ishikari Bay.
</item 17>

<item 18>
Orange River
Orange Gariep, Oranje, Senqu River Sunset over the Orange River near Upington in the Northern Cape Countries Lesotho, South Africa, Namibia Tributaries - right
Caledon River, Vaal River, Fish River (Namibia) Landmarks Gariep Dam, Augrabies Falls Source Thaba Putsoa - location Maloti Mountains (Drakensberg), Lesotho -
elevation 3,350 m (10,991 ft) Mouth Alexander Bay - location Atlantic Ocean Length 2,200 km (1,367 mi) Basin 973,000 km (375,677 sq mi) Discharge - average 365
m / s (12,890 cu ft / s) The course and watershed of the Orange River, Caledon River and Vaal River. This map shows a conservative border for the watershed.
Specifically, the Kalahari basin is excluded, as some sources say it is endorheic. Some other sources using computational methods show a basin which includes
parts of Botswana (and hence of the Kalahari).
</item 18>

<item 19>
Metsimotlhabe River
The Metsimotlhabe River is the largest river in the Kweneng District of Botswana, draining the area that lies to the south of Molepolole into the Notwane River,
in turn a tributary of the Limpopo River.
</item 19>

<item 20>
Šešuvis
The Šešuvis is a river in western Lithuania and the main tributary of the Jūra River. Šešuvis begins northwest of Raseiniai and flows mostly in the southwest
direction. Its main tributaries are the Ančia, Šaltuona, Agluona, Žalpė, and Įkojis rivers. There are almost no lakes in Šešuvis' basin therefore its water
level is subject to great seasonal fluctuations.
</item 20>

<item 21>
Murrah River
Formed by the confluence of the Mumbulla Creek and Dry River, approximately southeast by south of Quaama, the Murrah River flows generally east, before flowing
into Murrah Lagoon and reaching its mouth into the Tasman Sea of the South Pacific Ocean north of Murrah Beach. The length of the course of the river varies
between and .
</item 21>

<item 22>
Munmurra River
Munmurra River, a perennial river of the Hunter River catchment, is located in the Upper Hunter region of New South Wales, Australia.
</item 22>

<item 23>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 23>

<item 24>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 24>

<item 25>
Potomac River
The Potomac River (/ pəˈtoʊmək / (listen)) is located along the mid-Atlantic Ocean coast of the United States and flows into the Chesapeake Bay. The river (main
stem and North Branch) is approximately 405 miles (652 km) long, with a drainage area of about 14,700 square miles (38,000 km). In terms of area, this makes the
Potomac River the fourth largest river along the Atlantic coast of the United States and the 21st largest in the United States. Over 5 million people live
within the Potomac watershed.
</item 25>

<item 26>
Naas River
The Naas River, a perennial stream of the Murrumbidgee catchment within the Murray-Darling basin, is located in the Australian Capital Territory, Australia.
</item 26>

<item 27>
Klehini River
The Klehini River is about long from its source in British Columbia to its mouth at the Chilkat River, of which it is the largest tributary. The Klehini River
is renowned for its salmon runs, its biannual congregation of bald eagles—the second largest in the Haines area after the Chilkat River's Council Grounds—and
for the Klehini Falls. The Klehini also delineates the northern boundary of the Chilkat Range.
</item 27>

<item 28>
Namibia
Namibia (i/nəˈmɪbiə/, /næˈ-/), officially the Republic of Namibia (German:  Republik Namibia (help·info); Afrikaans: Republiek van Namibië) is a country in
southern Africa whose western border is the Atlantic Ocean. It shares land borders with Zambia and Angola to the north, Botswana to the east and South Africa to
the south and east. Although it does not border Zimbabwe, a part of less than 200 metres of the Zambezi River (essentially a small bulge in Botswana to achieve
a Botswana/Zambia micro-border) separates it from that country. Namibia gained independence from South Africa on 21 March 1990, following the Namibian War of
Independence. Its capital and largest city is Windhoek, and it is a member state of the United Nations (UN), the Southern African Development Community (SADC),
the African Union (AU), and the Commonwealth of Nations.
</item 28>

<item 29>
Morrumbene District
Morrumbene District is a district of Inhambane Province in south-east Mozambique. Its principal town is Morrumbene. The district is located at the east of the
province and borders with Massinga District in the north, Homoine District in the south, and with Funhalouro District in the west. In the east, the district is
bounded by the Indian Ocean. The area of the district is . In terms of the area, this is the biggest district of Inhambane Province. It has a population of
124,471 .
</item 29>

<item 30>
Kinyarwanda
Kinyarwanda (), known as Urufumbira in Kisoro, Uganda, is an official language of Rwanda and a dialect of the Rwanda-Rundi language spoken by at least 12
million people in Rwanda, Eastern Democratic Republic of the Congo and adjacent parts of southern Uganda (the mutually intelligible Kirundi dialect is the
official language of neighbouring Burundi). Kinyabwisha and Kinyamulenge are the mutually intelligible dialects spoken in North Kivu and South Kivu provinces of
neighbouring DR Congo.
</item 30>

<item 31>
Utva River (Perm Krai)
Utva () is a river in Perm Krai, Russia, a right tributary of the Veslyana River, which in turn is a tributary of the Kama River. The river is long, and its
drainage basin covers . The source of the river is in the extreme southwest of the Gaynsky District of Perm Krai, near the border with Kirov Oblast and the Komi
Republic. The main tributaries are the Chugrum River (right) and the Yuzhnaya Anva River (left).
</item 31>

<item 32>
Ngaruroro River
The Ngaruroro is one of several rivers that helped form the alluvial Heretaunga Plains at the south end of the coast of Hawke Bay. The course of the Ngaruroro
has changed several times, originally flowing down what is now the Clive River. It changed to much of its present course in 1867 during a major flood. In 1969,
the bottom 4 km of river was diverted more directly to the coast (near Pakowhai Road) in an effort to reduce flooding. The Karamu and Clive remain as rivers,
but drain a smaller catchment.
</item 32>

<item 33>
Humaya River
The Humaya River is a river in the state of Sinaloa, Mexico, that connects to the Tamazula River in the city of Culiacán to form the Culiacán River. The source
of the river is the Sierra Madre Occidental mountains. The water flows from the north of the city. The water then flows to the Pacific Ocean.
</item 33>

<item 34>
Upper Klamath Lake
Upper Klamath Lake (sometimes called Klamath Lake) (Klamath:? ews, ``lake '') is a large, shallow freshwater lake east of the Cascade Range in south - central
Oregon in the United States. The largest body of fresh water by surface area in Oregon, it is approximately 25 miles (40 km) long and 8 miles (13 km) wide and
extends northwest from the city of Klamath Falls. It sits at an average elevation of 4,140 feet (1,260 m).
</item 34>

<item 35>
Water supply and sanitation in South Africa
Total annual water withdrawal was estimated at 12.5 km3 in 2000, of which about 17% was for municipal water use. In the northern parts of the country, both
surface water and groundwater resources are nearly fully developed and utilised. In the well - watered southeastern regions of the country significant
undeveloped and little - used resources exist. The Gauteng area around Johannesburg, which is very water scarce, receives water from various dams in the area
such as the Vaal Dam and imports water from the Orange River system through the Lesotho Highlands Water Project, in particular from the Katse Dam. Cape Town
receives its drinking water from an extensive system of rivers and dams, including the Berg River Dam.
</item 35>

<item 36>
Columbia Bar
The Columbia Bar, also frequently called the Columbia River Bar, is a system of bars and shoals at the mouth of the Columbia River spanning the U.S. states of
Oregon and Washington. The bar is about 3 miles (5 km) wide and 6 miles (10 km) long.
</item 36>

<item 37>
Mzingwane River
The Mzingwane River, formerly known Umzingwane River as or Umzingwani River is a major left-bank tributary of the Limpopo River in Zimbabwe. It rises near Fort
Usher, Matobo District, south of Bulawayo and flows into the Limpopo River near Beitbridge, downstream of the mouth of the Shashe River and upstream of the
mouth of the Bubye River.
</item 37>

<item 38>
Battle of Blood River
The Battle of Blood River (; ) is the name given for the battle fought between 470 Voortrekkers ("Pioneers"), led by Andries Pretorius, and an estimated "10,000
to 15,000" Zulu on the bank of the Ncome River on 16 December 1838, in what is today KwaZulu-Natal, South Africa. Casualties amounted to over 3,000 of King
Dingane's soldiers dead, including two Zulu princes competing with Prince Mpande for the Zulu throne. Three Pioneer commando members were lightly wounded,
including Pretorius.
</item 38>

<item 39>
R359 (South Africa)
The R359 is a regional route in the Northern Cape province of South Africa that runs along the south bank of the Orange River from Augrabies Falls through
Augrabies and Kakamas to Upington.
</item 39>

<item 40>
Ngunguru River
The Ngunguru River is a river of the Northland Region of New Zealand's North Island. It initially flows southwest before turning east to flow into a long, wide
estuary which empties into Ngunguru Bay to the northwest of Whangarei. The town of Ngunguru sits on the estuary's north bank at its opening to the bay.
</item 40>

<item 41>
Wami Bridge
Wami Bridge is a bridge in Tanzania that crosses the Wami River. It lies on the A14 highway between Chalinze and Segera junctions.
</item 41>

<item 42>
Burundi
Burundi (, ), officially the Republic of Burundi (, ; , or ), is a landlocked country amid the African Great Lakes region where East and Central Africa
converge. It is bordered by Rwanda to the north, Tanzania to the east and southeast, and the Democratic Republic of the Congo to the west; Lake Tanganyika lies
along its southwestern border. The capital is Gitega, having moved from Bujumbura in February 2019.
</item 42>

<item 43>
Tarka River
The Tarka River is a river in the Eastern Cape, South Africa. Along with the Baviaans River, Grootbrak River and Kat River it is a major eastern tributary of
the Great Fish River. The Lake Arthur Dam and the Kommandodrif Dam are located in this river. The latter is included in the Commando Drift Nature Reserve.
</item 43>

<item 44>
Ekulu River
The River Ekulu is a long river and the largest body of water in the city of Enugu in Enugu State, southeastern Nigeria, and it originates in the same city as
well.
</item 44>

<item 45>
Willamette River
The Willamette River ( ) is a major tributary of the Columbia River, accounting for 12 to 15 percent of the Columbia's flow. The Willamette's main stem is long,
lying entirely in northwestern Oregon in the United States. Flowing northward between the Oregon Coast Range and the Cascade Range, the river and its
tributaries form the Willamette Valley, a basin that contains two-thirds of Oregon's population, including the state capital, Salem, and the state's largest
city, Portland, which surrounds the Willamette's mouth at the Columbia.
</item 45>

<item 46>
Ruaha National Park
Ruaha National Park is the largest national park in Tanzania. The addition of the Usangu Game Reserve and other important wetlands to the park in 2008 increased
its size to about 20,226 square kilometres (7,809 sq mi), making it the largest park in Tanzania and East Africa.
</item 46>

<item 47>
Nile
The Nile (Arabic: النيل ‎) is a major north - flowing river in northeastern Africa, and is commonly regarded as the longest river in the world, though some
sources cite the Amazon River as the longest. The Nile, which is 6,853 km (4,258 miles) long, is an ``international ''river as its drainage basin covers eleven
countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and
Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.
</item 47>

<item 48>
Kunwak River
The Kunwak River is a river of Nunavut, Canada. It flows northeast out of Tulemalu Lake and enters Tebesjuak Lake, Mallery Lake and Princess Mary Lake before
turning southeast and flowing into Thirty Mile Lake on the Kazan River.
</item 48>

<item 49>
Mummel River
Mummel River, a watercourse of the Manning River catchment, is located in the Northern Tablelands and Mid North Coast districts of New South Wales, Australia.
</item 49>

<item 50>
Pambula River
Pambula River rises in timbered highlands near the locality of Lochiel and flows generally east, flowing through Pambula Lake, before reaching its mouth into
the Tasman Sea of the South Pacific Ocean near the locality of Pambula Beach. The river descends over its course.
</item 50>
=== END ITEM id=b94e4cb29df64dde ===
