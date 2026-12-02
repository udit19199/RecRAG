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

=== ITEM id=86816fd5db2dcd57 ===
Gold sentences and facts:
Sentence 0: Year Laureate Country Rationale 1901 Wilhelm Conrad Röntgen Germany `` in recognition of the extraordinary services he has rendered by the discovery of the remarkable rays subsequently named after him '' 1902 Hendrik Lorentz Netherlands `` in recognition of the extraordinary service they rendered by their researches into the influence of magnetism upon radiation phenomena '' Pieter Zeeman Netherlands 1903 Antoine Henri Becquerel France `` for his discovery of spontaneous radioactivity '' Pierre Curie France `` for their joint researches on the radiation phenomena discovered by Professor Henri Becquerel '' Maria Skłodowska - Curie Poland France 1904 Lord Rayleigh United Kingdom `` for his investigations of the densities of the most important gases and for his discovery of argon in connection with these studies '' 1905 Philipp Eduard Anton von Lenard Austria - Hungary Germany `` for his work on cathode rays '' 1906 Joseph John Thomson United Kingdom `` for his theoretical and experimental investigations on the conduction of electricity by gases '' 1907 Albert Abraham Michelson United States Poland `` for his optical precision instruments and the spectroscopic and metrological investigations carried out with their aid '' 1908 Gabriel Lippmann France `` for his method of reproducing colours photographically based on the phenomenon of interference '' 1909 Guglielmo Marconi Italy `` for their contributions to the development of wireless telegraphy '' Karl Ferdinand Braun Germany 1910 Johannes Diderik van der Waals Netherlands `` for his work on the equation of state for gases and liquids '' 1911 Wilhelm Wien Germany `` for his discoveries regarding the laws governing the radiation of heat '' 1912 Nils Gustaf Dalén Sweden `` for his invention of automatic valves designed to be used in combination with gas accumulators in lighthouses and buoys '' 1913 Heike Kamerlingh - Onnes Netherlands `` for his investigations on the properties of matter at low temperatures which led , inter alia , to the production of liquid helium '' 1914 Max von Laue Germany `` For his discovery of the diffraction of X-rays by crystals '' , an important step in the development of X-ray spectroscopy . 1915 William Henry Bragg United Kingdom `` For their services in the analysis of crystal structure by means of X-rays '' , an important step in the development of X-ray crystallography William Lawrence Bragg Australia United Kingdom 1916 Not awarded World War I 1917 Charles Glover Barkla United Kingdom `` For his discovery of the characteristic Röntgen radiation of the elements '' , another important step in the development of X-ray spectroscopy 1918 Max Planck Germany `` for the services he rendered to the advancement of physics by his discovery of energy quanta '' 1919 Johannes Stark Germany `` for his discovery of the Doppler effect in canal rays and the splitting of spectral lines in electric fields '' 1920 Charles Édouard Guillaume Switzerland `` for the service he has rendered to precision measurements in physics by his discovery of anomalies in nickel - steel alloys '' 1921 Albert Einstein Germany Switzerland `` for his services to theoretical physics , and especially for his discovery of the law of the photoelectric effect '' 1922 Niels Bohr Denmark `` for his services in the investigation of the structure of atoms and of the radiation emanating from them '' 1923 Robert Andrews Millikan United States `` for his work on the elementary charge of electricity and on the photoelectric effect '' 1924 Manne Siegbahn Sweden `` for his discoveries and research in the field of X-ray spectroscopy '' 1925 James Franck Germany `` for their discovery of the laws governing the impact of an electron upon an atom '' Gustav Hertz Germany 1926 Jean Baptiste Perrin France `` for his work on the discontinuous structure of matter , and especially for his discovery of sedimentation equilibrium '' 1927 Arthur Holly Compton United States `` for his discovery of the effect named after him '' Charles Thomson Rees Wilson United Kingdom `` for his method of making the paths of electrically charged particles visible by condensation of vapour '' 1928 Owen Willans Richardson United Kingdom `` for his work on the thermionic phenomenon and especially for the discovery of the law named after him '' 1929 Louis Victor Pierre Raymond , 7th Duc de Broglie France `` for his discovery of the wave nature of electrons '' 1930 Chandrasekhara Venkata Raman India `` for his work on the scattering of light and for the discovery of the effect named after him '' 1931 Not awarded 1932 Werner Heisenberg Germany `` for the creation of quantum mechanics , the application of which has , inter alia , led to the discovery of the allotropic forms of hydrogen '' 1933 Erwin Schrödinger Austria `` for the discovery of new productive forms of atomic theory '' Paul Dirac United Kingdom 1934 Not awarded 1935 James Chadwick United Kingdom `` for the discovery of the neutron '' 1936 Victor Francis Hess Austria `` for his discovery of cosmic radiation '' Carl David Anderson United States `` for his discovery of the positron '' 1937 Clinton Joseph Davisson United States `` for their experimental discovery of the diffraction of electrons by crystals '' George Paget Thomson United Kingdom 1938 Enrico Fermi Italy `` for his demonstrations of the existence of new radioactive elements produced by neutron irradiation , and for his related discovery of nuclear reactions brought about by slow neutrons '' 1939 Ernest Lawrence United States `` for the invention and development of the cyclotron and for results obtained with it , especially with regard to artificial radioactive elements '' 1940 Not awarded World War II 1941 Not awarded World War II 1942 Not awarded World War II 1943 Otto Stern United States `` for his contribution to the development of the molecular ray method and his discovery of the magnetic moment of the proton '' 1944 Isidor Isaac Rabi United States Poland `` for his resonance method for recording the magnetic properties of atomic nuclei '' 1945 Wolfgang Pauli Austria `` for the discovery of the Exclusion Principle , also called the Pauli principle '' 1946 Percy Williams Bridgman United States `` for the invention of an apparatus to produce extremely high pressures , and for the discoveries he made there within the field of high pressure physics '' 1947 Edward Victor Appleton United Kingdom `` for his investigations of the physics of the upper atmosphere especially for the discovery of the so - called Appleton layer '' 1948 Patrick Maynard Stuart Blackett United Kingdom `` for his development of the Wilson cloud chamber method , and his discoveries therewith in the fields of nuclear physics and cosmic radiation '' 1949 Hideki Yukawa Japan `` for his prediction of the existence of mesons on the basis of theoretical work on nuclear forces '' 1950 Cecil Frank Powell United Kingdom `` for his development of the photographic method of studying nuclear processes and his discoveries regarding mesons made with this method '' 1951 John Douglas Cockcroft United Kingdom `` for their pioneer work on the transmutation of atomic nuclei by artificially accelerated atomic particles '' Ernest Thomas Sinton Walton Ireland 1952 Felix Bloch Switzerland United States `` for their development of new methods for nuclear magnetic precision measurements and discoveries in connection therewith '' Edward Mills Purcell United States 1953 Frits Zernike Netherlands `` for his demonstration of the phase contrast method , especially for his invention of the phase contrast microscope '' 1954 Max Born West Germany `` for his fundamental research in quantum mechanics , especially for his statistical interpretation of the wavefunction '' Walther Bothe West Germany `` for the coincidence method and his discoveries made therewith '' 1955 Willis Eugene Lamb United States `` for his discoveries concerning the fine structure of the hydrogen spectrum '' Polykarp Kusch United States Germany `` for his precision determination of the magnetic moment of the electron '' 1956 John Bardeen United States `` for their researches on semiconductors and their discovery of the transistor effect '' Walter Houser Brattain United States William Bradford Shockley United States 1957 Tsung - Dao Lee Republic of China `` for their penetrating investigation of the so - called parity laws which has led to important discoveries regarding the elementary particles '' Chen Ning Yang Republic of China 1958 Pavel Alekseyevich Cherenkov Soviet Union `` for the discovery and the interpretation of the Cherenkov effect '' Ilya Frank Soviet Union Igor Yevgenyevich Tamm Soviet Union 1959 Emilio Gino Segrè Italy United States `` for their discovery of the antiproton '' Owen Chamberlain United States 1960 Donald Arthur Glaser United States `` for the invention of the bubble chamber '' 1961 Robert Hofstadter United States `` for his pioneering studies of electron scattering in atomic nuclei and for his thereby achieved discoveries concerning the structure of the nucleons '' Rudolf Ludwig Mössbauer West Germany `` for his researches concerning the resonance absorption of gamma radiation and his discovery in this connection of the effect which bears his name '' 1962 Lev Davidovich Landau Soviet Union `` for his pioneering theories for condensed matter , especially liquid helium '' 1963 Eugene Paul Wigner Hungary United States `` for his contributions to the theory of the atomic nucleus and the elementary particles , particularly through the discovery and application of fundamental symmetry principles '' Maria Goeppert - Mayer United States `` for their discoveries concerning nuclear shell structure '' J. Hans D. Jensen West Germany 1964 Nicolay Gennadiyevich Basov Soviet Union `` for fundamental work in the field of quantum electronics , which has led to the construction of oscillators and amplifiers based on the maser -- laser principle '' Alexander Prokhorov Soviet Union Charles Hard Townes United States 1965 Richard Phillips Feynman United States `` for their fundamental work in quantum electrodynamics ( QED ) , with deep - ploughing consequences for the physics of elementary particles '' Julian Schwinger United States Shin'ichirō Tomonaga Japan 1966 Alfred Kastler France `` for the discovery and development of optical methods for studying Hertzian resonances in atoms '' 1967 Hans Albrecht Bethe United States `` for his contributions to the theory of nuclear reactions , especially his discoveries concerning the energy production in stars '' 1968 Luis Walter Alvarez United States `` for his decisive contributions to elementary particle physics , in particular the discovery of a large number of resonance states , made possible through his development of the technique of using hydrogen bubble chamber and data analysis '' 1969 Murray Gell - Mann United States `` for his contributions and discoveries concerning the classification of elementary particles and their interactions '' 1970 Hannes Olof Gösta Alfvén Sweden `` for fundamental work and discoveries in magneto - hydrodynamics with fruitful applications in different parts of plasma physics '' Louis Néel France `` for fundamental work and discoveries concerning antiferromagnetism and ferrimagnetism which have led to important applications in solid state physics '' 1971 Dennis Gabor Hungary United Kingdom `` for his invention and development of the holographic method '' 1972 John Bardeen United States `` for their jointly developed theory of superconductivity , usually called the BCS - theory '' Leon Neil Cooper United States John Robert Schrieffer United States 1973 Leo Esaki Japan `` for their experimental discoveries regarding tunneling phenomena in semiconductors and superconductors , respectively '' Ivar Giaever United States Norway Brian David Josephson United Kingdom `` for his theoretical predictions of the properties of a supercurrent through a tunnel barrier , in particular those phenomena which are generally known as the Josephson effect '' Martin Ryle United Kingdom `` for their pioneering research in radio astrophysics : Ryle for his observations and inventions , in particular of the aperture synthesis technique , and Hewish for his decisive role in the discovery of pulsars '' Antony Hewish United Kingdom Aage Bohr Denmark `` for the discovery of the connection between collective motion and particle motion in atomic nuclei and the development of the theory of the structure of the atomic nucleus based on this connection '' Ben Roy Mottelson Denmark Leo James Rainwater United States 1976 Burton Richter United States `` for their pioneering work in the discovery of a heavy elementary particle of a new kind '' Samuel Chao Chung Ting United States 1977 Philip Warren Anderson United States `` for their fundamental theoretical investigations of the electronic structure of magnetic and disordered systems '' Nevill Francis Mott United Kingdom John Hasbrouck Van Vleck United States 1978 Pyotr Leonidovich Kapitsa Soviet Union `` for his basic inventions and discoveries in the area of low - temperature physics '' Arno Allan Penzias United States `` for their discovery of cosmic microwave background radiation '' Robert Woodrow Wilson United States 1979 Sheldon Lee Glashow United States `` for their contributions to the theory of the unified weak and electromagnetic interaction between elementary particles , including , inter alia , the prediction of the weak neutral current '' Abdus Salam Pakistan Steven Weinberg United States 1980 James Watson Cronin United States `` for the discovery of violations of fundamental symmetry principles in the decay of neutral K - mesons '' Val Logsdon Fitch United States 1981 Nicolaas Bloembergen Netherlands United States `` for their contribution to the development of laser spectroscopy '' Arthur Leonard Schawlow United States Kai Manne Börje Siegbahn Sweden `` for his contribution to the development of high - resolution electron spectroscopy '' 1982 Kenneth G. Wilson United States `` for his theory for critical phenomena in connection with phase transitions '' Subrahmanyan Chandrasekhar India United States `` for his theoretical studies of the physical processes of importance to the structure and evolution of the stars '' William Alfred Fowler United States `` for his theoretical and experimental studies of the nuclear reactions of importance in the formation of the chemical elements in the universe '' 1984 Carlo Rubbia Italy `` for their decisive contributions to the large project , which led to the discovery of the field particles W and Z , communicators of weak interaction '' Simon van der Meer Netherlands 1985 Klaus von Klitzing West Germany `` for the discovery of the quantized Hall effect '' 1986 Ernst Ruska West Germany `` for his fundamental work in electron optics , and for the design of the first electron microscope '' Gerd Binnig West Germany `` for their design of the scanning tunneling microscope '' Heinrich Rohrer Switzerland Johannes Georg Bednorz West Germany `` for their important break - through in the discovery of superconductivity in ceramic materials '' Karl Alexander Müller Switzerland 1988 Leon Max Lederman United States `` for the neutrino beam method and the demonstration of the doublet structure of the leptons through the discovery of the muon neutrino '' Melvin Schwartz United States Jack Steinberger United States 1989 Norman Foster Ramsey United States `` for the invention of the separated oscillatory fields method and its use in the hydrogen maser and other atomic clocks '' Hans Georg Dehmelt United States Germany `` for the development of the ion trap technique '' Wolfgang Paul West Germany 1990 Jerome I. Friedman United States `` for their pioneering investigations concerning deep inelastic scattering of electrons on protons and bound neutrons , which have been of essential importance for the development of the quark model in particle physics '' Henry Way Kendall United States Richard E. Taylor Canada 1991 Pierre - Gilles de Gennes France `` for discovering that methods developed for studying order phenomena in simple systems can be generalized to more complex forms of matter , in particular to liquid crystals and polymers '' 1992 Georges Charpak France Poland `` for his invention and development of particle detectors , in particular the multiwire proportional chamber '' 1993 Russell Alan Hulse United States `` for the discovery of a new type of pulsar , a discovery that has opened up new possibilities for the study of gravitation '' Joseph Hooton Taylor , Jr . United States 1994 Bertram Brockhouse Canada `` for the development of neutron spectroscopy '' and `` for pioneering contributions to the development of neutron scattering techniques for studies of condensed matter '' Clifford Glenwood Shull United States `` for the development of the neutron diffraction technique '' and `` for pioneering contributions to the development of neutron scattering techniques for studies of condensed matter '' 1995 Martin Lewis Perl United States `` for the discovery of the tau lepton '' and `` for pioneering experimental contributions to lepton physics '' Frederick Reines United States `` for the detection of the neutrino '' and `` for pioneering experimental contributions to lepton physics '' David Morris Lee United States `` for their discovery of superfluidity in helium - 3 '' Douglas D. Osheroff United States Robert Coleman Richardson United States 1997 Steven Chu United States `` for development of methods to cool and trap atoms with laser light . '' Claude Cohen - Tannoudji France William Daniel Phillips United States 1998 Robert B. Laughlin United States `` for their discovery of a new form of quantum fluid with fractionally charged excitations '' Horst Ludwig Störmer Germany Daniel Chee Tsui Republic of China United States 1999 Gerard ' t Hooft Netherlands `` for elucidating the quantum structure of electroweak interactions in physics '' Martinus J.G. Veltman Netherlands 2000 Zhores Ivanovich Alferov Russia `` for developing semiconductor heterostructures used in high - speed - and optoelectronics '' Herbert Kroemer Germany Jack St. Clair Kilby United States `` for his part in the invention of the integrated circuit '' 2001 Eric Allin Cornell United States `` for the achievement of Bose -- Einstein condensation in dilute gases of alkali atoms , and for early fundamental studies of the properties of the condensates '' Carl Edwin Wieman United States Wolfgang Ketterle Germany 2002 Raymond Davis , Jr . United States `` for pioneering contributions to astrophysics , in particular for the detection of cosmic neutrinos '' Masatoshi Koshiba Japan Riccardo Giacconi Italy United States `` for pioneering contributions to astrophysics , which have led to the discovery of cosmic X-ray sources '' 2003 Alexei Alexeyevich Abrikosov Russia United States `` for pioneering contributions to the theory of superconductors and superfluids '' Vitaly Lazarevich Ginzburg Russia Anthony James Leggett United Kingdom United States David J. Gross United States `` for the discovery of asymptotic freedom in the theory of the strong interaction '' Hugh David Politzer United States Frank Wilczek United States 2005 Roy J. Glauber United States `` for his contribution to the quantum theory of optical coherence '' John L. Hall United States `` for their contributions to the development of laser - based precision spectroscopy , including the optical frequency comb technique '' Theodor W. Hänsch Germany 2006 John C. Mather United States `` for their discovery of the blackbody form and anisotropy of the cosmic microwave background radiation '' George F. Smoot United States 2007 Albert Fert France `` for the discovery of giant magnetoresistance '' Peter Grünberg Germany 2008 Makoto Kobayashi Japan `` for the discovery of the origin of the broken symmetry which predicts the existence of at least three families of quarks in nature '' Toshihide Maskawa Japan Yoichiro Nambu Japan United States `` for the discovery of the mechanism of spontaneous broken symmetry in subatomic physics '' 2009 Charles K. Kao Hong Kong United Kingdom United States `` for groundbreaking achievements concerning the transmission of light in fibers for optical communication '' Willard S. Boyle Canada United States `` for the invention of an imaging semiconductor circuit -- the CCD sensor '' George E. Smith United States Andre Geim Russia United Kingdom Netherlands `` for groundbreaking experiments regarding the two - dimensional material graphene '' Konstantin Novoselov Russia United Kingdom 2011 Saul Perlmutter United States `` for the discovery of the accelerating expansion of the Universe through observations of distant supernovae '' Brian P. Schmidt Australia United States Adam G. Riess United States 2012 Serge Haroche France `` for ground - breaking experimental methods that enable measuring and manipulation of individual quantum systems . '' David J. Wineland United States 2013 François Englert Belgium `` for the theoretical discovery of a mechanism that contributes to our understanding of the origin of mass of subatomic particles , and which recently was confirmed through the discovery of the predicted fundamental particle , by the ATLAS and CMS experiments at CERN 's Large Hadron Collider '' Peter Higgs United Kingdom 2014 Isamu Akasaki Japan `` for the invention of efficient blue light - emitting diodes which has enabled bright and energy - saving white light sources '' Hiroshi Amano Japan Shuji Nakamura Japan United States 2015 Takaaki Kajita Japan `` for the discovery of neutrino oscillations , which shows that neutrinos have mass '' Arthur B. McDonald Canada 2016 David J. Thouless United Kingdom United States `` for theoretical discoveries of topological phase transitions and topological phases of matter '' F. Duncan M. Haldane United Kingdom United States John M. Kosterlitz United Kingdom United States 2017 Rainer Weiss Germany United States `` for decisive contributions to the LIGO detector and the observation of gravitational waves '' Kip Thorne United States Barry Barish United States
  Fact 0.0: 1901: Wilhelm Conrad Röntgen of Germany won the physics prize for the discovery of the remarkable rays later named after him
  Fact 0.1: 1902: Hendrik Lorentz of the Netherlands won the physics prize for research into the influence of magnetism upon radiation phenomena
  Fact 0.2: 1902: Pieter Zeeman of the Netherlands shared the physics prize with Hendrik Lorentz
  Fact 0.3: 1903: Antoine Henri Becquerel of France won the physics prize for the discovery of spontaneous radioactivity
  Fact 0.4: 1903: Pierre Curie of France shared the physics prize for joint research on the radiation phenomena discovered by Henri Becquerel
  Fact 0.5: 1903: Maria Skłodowska-Curie, listed as Poland and France, shared the physics prize for the same joint research on radiation phenomena
  Fact 0.6: 1904: Lord Rayleigh of the United Kingdom won the physics prize for investigating the densities of the most important gases
  Fact 0.7: 1904: Lord Rayleigh of the United Kingdom won the physics prize for discovering argon
  Fact 0.8: 1905: Philipp Eduard Anton von Lenard, listed as Austria-Hungary and Germany, won the physics prize for his work on cathode rays
  Fact 0.9: 1906: Joseph John Thomson of the United Kingdom won the physics prize for theoretical and experimental investigations of electricity conduction by gases
  Fact 0.10: 1907: Albert Abraham Michelson, listed as the United States and Poland, won the physics prize for optical precision instruments
  Fact 0.11: 1907: Albert Abraham Michelson won the physics prize for spectroscopic and metrological investigations carried out with those instruments
  Fact 0.12: 1908: Gabriel Lippmann of France won the physics prize for a method of reproducing colours photographically based on interference
  Fact 0.13: 1909: Guglielmo Marconi of Italy won the physics prize for contributions to the development of wireless telegraphy
  Fact 0.14: 1909: Karl Ferdinand Braun of Germany shared the physics prize for contributions to wireless telegraphy
  Fact 0.15: 1910: Johannes Diderik van der Waals of the Netherlands won the physics prize for work on the equation of state for gases and liquids
  Fact 0.16: 1911: Wilhelm Wien of Germany won the physics prize for discoveries regarding the laws governing the radiation of heat
  Fact 0.17: 1912: Nils Gustaf Dalén of Sweden won the physics prize for inventing automatic valves used with gas accumulators in lighthouses and buoys
  Fact 0.18: 1913: Heike Kamerlingh-Onnes of the Netherlands won the physics prize for investigations of matter at low temperatures, which led to the production of liquid helium
  Fact 0.19: 1914: Max von Laue of Germany won the physics prize for discovering the diffraction of X-rays by crystals
  Fact 0.20: 1915: William Henry Bragg of the United Kingdom shared the physics prize for analysing crystal structure by means of X-rays
  Fact 0.21: 1915: William Lawrence Bragg, listed as Australia and the United Kingdom, shared the physics prize for analysing crystal structure by means of X-rays
  Fact 0.22: 1916: No physics prize was awarded because of World War I
  Fact 0.23: 1917: Charles Glover Barkla of the United Kingdom won the physics prize for discovering the characteristic Röntgen radiation of the elements
  Fact 0.24: 1918: Max Planck of Germany won the physics prize for services to physics through his discovery of energy quanta
  Fact 0.25: 1919: Johannes Stark of Germany won the physics prize for discovering the Doppler effect in canal rays and the splitting of spectral lines in electric fields
  Fact 0.26: 1920: Charles Édouard Guillaume of Switzerland won the physics prize for precision measurements in physics through his discovery of anomalies in nickel-steel alloys
  Fact 0.27: 1921: Albert Einstein, listed as Germany and Switzerland, won the physics prize for services to theoretical physics
  Fact 0.28: 1921: Albert Einstein won the physics prize especially for discovering the law of the photoelectric effect
  Fact 0.29: 1922: Niels Bohr of Denmark won the physics prize for investigating the structure of atoms and the radiation emanating from them
  Fact 0.30: 1923: Robert Andrews Millikan of the United States won the physics prize for work on the elementary charge of electricity and on the photoelectric effect
  Fact 0.31: 1924: Manne Siegbahn of Sweden won the physics prize for discoveries and research in X-ray spectroscopy
  Fact 0.32: 1925: James Franck of Germany won the physics prize for discovering the laws governing the impact of an electron upon an atom
  Fact 0.33: 1925: Gustav Hertz of Germany shared the physics prize with James Franck
  Fact 0.34: 1926: Jean Baptiste Perrin of France won the physics prize for work on the discontinuous structure of matter, especially discovering sedimentation equilibrium
  Fact 0.35: 1927: Arthur Holly Compton of the United States won the physics prize for discovering the effect named after him
  Fact 0.36: 1927: Charles Thomson Rees Wilson of the United Kingdom shared the physics prize for a method of making charged particle paths visible by condensation of vapour
  Fact 0.37: 1928: Owen Willans Richardson of the United Kingdom won the physics prize for work on the thermionic phenomenon and discovering the law named after him
  Fact 0.38: 1929: Louis Victor Pierre Raymond, 7th Duc de Broglie, of France won the physics prize for discovering the wave nature of electrons
  Fact 0.39: 1930: Chandrasekhara Venkata Raman of India won the physics prize for work on the scattering of light and discovering the effect named after him
  Fact 0.40: 1931: No physics prize was awarded
  Fact 0.41: 1932: Werner Heisenberg of Germany won the physics prize for creating quantum mechanics, whose application led to the discovery of allotropic forms of hydrogen
  Fact 0.42: 1933: Erwin Schrödinger of Austria won the physics prize for discovering new productive forms of atomic theory
  Fact 0.43: 1933: Paul Dirac of the United Kingdom shared the physics prize for work on atomic theory
  Fact 0.44: 1934: No physics prize was awarded
  Fact 0.45: 1935: James Chadwick of the United Kingdom won the physics prize for discovering the neutron
  Fact 0.46: 1936: Victor Francis Hess of Austria won the physics prize for discovering cosmic radiation
  Fact 0.47: 1936: Carl David Anderson of the United States shared the physics prize for discovering the positron
  Fact 0.48: 1937: Clinton Joseph Davisson of the United States shared the physics prize for the experimental discovery of electron diffraction by crystals
  Fact 0.49: 1937: George Paget Thomson of the United Kingdom shared the physics prize for the experimental discovery of electron diffraction by crystals
  Fact 0.50: 1938: Enrico Fermi of Italy won the physics prize for demonstrating new radioactive elements produced by neutron irradiation
  Fact 0.51: 1938: Enrico Fermi won the physics prize for discovering nuclear reactions brought about by slow neutrons
  Fact 0.52: 1939: Ernest Lawrence of the United States won the physics prize for inventing and developing the cyclotron
  Fact 0.53: 1939: Ernest Lawrence won the physics prize for results obtained with the cyclotron, especially on artificial radioactive elements
  Fact 0.54: 1940: No physics prize was awarded because of World War II
  Fact 0.55: 1941: No physics prize was awarded because of World War II
  Fact 0.56: 1942: No physics prize was awarded because of World War II
  Fact 0.57: 1943: Otto Stern of the United States won the physics prize for developing the molecular ray method
  Fact 0.58: 1943: Otto Stern won the physics prize for discovering the magnetic moment of the proton
  Fact 0.59: 1944: Isidor Isaac Rabi, listed as the United States and Poland, won the physics prize for his resonance method for recording the magnetic properties of atomic nuclei
  Fact 0.60: 1945: Wolfgang Pauli of Austria won the physics prize for discovering the Exclusion Principle, also called the Pauli principle
  Fact 0.61: 1946: Percy Williams Bridgman of the United States won the physics prize for inventing an apparatus to produce extremely high pressures
  Fact 0.62: 1946: Percy Williams Bridgman won the physics prize for discoveries he made within high pressure physics
  Fact 0.63: 1947: Edward Victor Appleton of the United Kingdom won the physics prize for investigating the physics of the upper atmosphere
  Fact 0.64: 1947: Edward Victor Appleton won the physics prize especially for discovering the so-called Appleton layer
  Fact 0.65: 1948: Patrick Maynard Stuart Blackett of the United Kingdom won the physics prize for developing the Wilson cloud chamber method
  Fact 0.66: 1948: Patrick Maynard Stuart Blackett won the physics prize for discoveries with that method in nuclear physics and cosmic radiation
  Fact 0.67: 1949: Hideki Yukawa of Japan won the physics prize for predicting the existence of mesons from theoretical work on nuclear forces
  Fact 0.68: 1950: Cecil Frank Powell of the United Kingdom won the physics prize for developing the photographic method of studying nuclear processes
  Fact 0.69: 1950: Cecil Frank Powell won the physics prize for discoveries regarding mesons made with that method
  Fact 0.70: 1951: John Douglas Cockcroft of the United Kingdom shared the physics prize for pioneer work on transmuting atomic nuclei with artificially accelerated particles
  Fact 0.71: 1951: Ernest Thomas Sinton Walton of Ireland shared the physics prize for pioneer work on transmuting atomic nuclei with artificially accelerated particles
  Fact 0.72: 1952: Felix Bloch, listed as Switzerland and the United States, shared the physics prize for developing new methods for nuclear magnetic precision measurements
  Fact 0.73: 1952: Edward Mills Purcell of the United States shared the physics prize for developing new methods for nuclear magnetic precision measurements
  Fact 0.74: 1953: Frits Zernike of the Netherlands won the physics prize for demonstrating the phase contrast method
  Fact 0.75: 1953: Frits Zernike won the physics prize especially for inventing the phase contrast microscope
  Fact 0.76: 1954: Max Born of West Germany won the physics prize for fundamental research in quantum mechanics
  Fact 0.77: 1954: Max Born won the physics prize especially for his statistical interpretation of the wavefunction
  Fact 0.78: 1954: Walther Bothe of West Germany shared the physics prize for the coincidence method and his discoveries made with it
  Fact 0.79: 1955: Willis Eugene Lamb of the United States won the physics prize for discoveries concerning the fine structure of the hydrogen spectrum
  Fact 0.80: 1955: Polykarp Kusch, listed as the United States and Germany, shared the physics prize for precisely determining the magnetic moment of the electron
  Fact 0.81: 1956: John Bardeen of the United States shared the physics prize for researches on semiconductors and discovering the transistor effect
  Fact 0.82: 1956: Walter Houser Brattain of the United States shared the physics prize for researches on semiconductors and discovering the transistor effect
  Fact 0.83: 1956: William Bradford Shockley of the United States shared the physics prize for researches on semiconductors and discovering the transistor effect
  Fact 0.84: 1957: Tsung-Dao Lee of the Republic of China shared the physics prize for investigating the so-called parity laws
  Fact 0.85: 1957: Chen Ning Yang of the Republic of China shared the physics prize for investigating the so-called parity laws
  Fact 0.86: 1958: Pavel Alekseyevich Cherenkov of the Soviet Union shared the physics prize for discovering and interpreting the Cherenkov effect
  Fact 0.87: 1958: Ilya Frank of the Soviet Union shared the physics prize for discovering and interpreting the Cherenkov effect
  Fact 0.88: 1958: Igor Yevgenyevich Tamm of the Soviet Union shared the physics prize for discovering and interpreting the Cherenkov effect
  Fact 0.89: 1959: Emilio Gino Segrè, listed as Italy and the United States, shared the physics prize for discovering the antiproton
  Fact 0.90: 1959: Owen Chamberlain of the United States shared the physics prize for discovering the antiproton
  Fact 0.91: 1960: Donald Arthur Glaser of the United States won the physics prize for inventing the bubble chamber
  Fact 0.92: 1961: Robert Hofstadter of the United States shared the physics prize for pioneering studies of electron scattering in atomic nuclei
  Fact 0.93: 1961: Robert Hofstadter shared the physics prize for discoveries about the structure of the nucleons
  Fact 0.94: 1961: Rudolf Ludwig Mössbauer of West Germany shared the physics prize for researches on the resonance absorption of gamma radiation
  Fact 0.95: 1961: Rudolf Ludwig Mössbauer shared the physics prize for discovering the effect that bears his name
  Fact 0.96: 1962: Lev Davidovich Landau of the Soviet Union won the physics prize for pioneering theories of condensed matter, especially liquid helium
  Fact 0.97: 1963: Eugene Paul Wigner, listed as Hungary and the United States, shared the physics prize for contributions to the theory of the atomic nucleus and elementary particles
  Fact 0.98: 1963: Eugene Paul Wigner shared the physics prize for discovering and applying fundamental symmetry principles
  Fact 0.99: 1963: Maria Goeppert-Mayer of the United States shared the physics prize for discoveries concerning nuclear shell structure
  Fact 0.100: 1963: J. Hans D. Jensen of West Germany shared the physics prize for discoveries concerning nuclear shell structure
  Fact 0.101: 1964: Nicolay Gennadiyevich Basov of the Soviet Union shared the physics prize for fundamental work in quantum electronics on the maser-laser principle
  Fact 0.102: 1964: Alexander Prokhorov of the Soviet Union shared the physics prize for fundamental work in quantum electronics on the maser-laser principle
  Fact 0.103: 1964: Charles Hard Townes of the United States shared the physics prize for fundamental work in quantum electronics on the maser-laser principle
  Fact 0.104: 1965: Richard Phillips Feynman of the United States shared the physics prize for fundamental work in quantum electrodynamics
  Fact 0.105: 1965: Julian Schwinger of the United States shared the physics prize for fundamental work in quantum electrodynamics
  Fact 0.106: 1965: Shin'ichirō Tomonaga of Japan shared the physics prize for fundamental work in quantum electrodynamics
  Fact 0.107: 1966: Alfred Kastler of France won the physics prize for discovering and developing optical methods for studying Hertzian resonances in atoms
  Fact 0.108: 1967: Hans Albrecht Bethe of the United States won the physics prize for contributions to the theory of nuclear reactions
  Fact 0.109: 1967: Hans Albrecht Bethe won the physics prize especially for discoveries about energy production in stars
  Fact 0.110: 1968: Luis Walter Alvarez of the United States won the physics prize for decisive contributions to elementary particle physics
  Fact 0.111: 1968: Luis Walter Alvarez won the physics prize especially for discovering many resonance states using the hydrogen bubble chamber technique
  Fact 0.112: 1969: Murray Gell-Mann of the United States won the physics prize for contributions and discoveries concerning the classification of elementary particles and their interactions
  Fact 0.113: 1970: Hannes Olof Gösta Alfvén of Sweden shared the physics prize for fundamental work in magneto-hydrodynamics
  Fact 0.114: 1970: Louis Néel of France shared the physics prize for fundamental work and discoveries concerning antiferromagnetism and ferrimagnetism
  Fact 0.115: 1971: Dennis Gabor, listed as Hungary and the United Kingdom, won the physics prize for inventing and developing the holographic method
  Fact 0.116: 1972: John Bardeen of the United States shared the physics prize for the jointly developed BCS theory of superconductivity
  Fact 0.117: 1972: Leon Neil Cooper of the United States shared the physics prize for the jointly developed BCS theory of superconductivity
  Fact 0.118: 1972: John Robert Schrieffer of the United States shared the physics prize for the jointly developed BCS theory of superconductivity
  Fact 0.119: 1973: Leo Esaki of Japan shared the physics prize for experimental discoveries regarding tunneling phenomena in semiconductors
  Fact 0.120: 1973: Ivar Giaever, listed as the United States and Norway, shared the physics prize for experimental discoveries regarding tunneling phenomena in superconductors
  Fact 0.121: 1973: Brian David Josephson of the United Kingdom shared the physics prize for theoretical predictions of supercurrent properties through a tunnel barrier
  Fact 0.122: 1973: Brian David Josephson shared the physics prize for predicting the phenomena known as the Josephson effect
  Fact 0.123: 1974: Martin Ryle of the United Kingdom shared the physics prize for pioneering research in radio astrophysics
  Fact 0.124: 1974: Martin Ryle shared the physics prize for inventing the aperture synthesis technique
  Fact 0.125: 1974: Antony Hewish of the United Kingdom shared the physics prize for his decisive role in discovering pulsars
  Fact 0.126: 1975: Aage Bohr of Denmark shared the physics prize for discovering the connection between collective motion and particle motion in atomic nuclei
  Fact 0.127: 1975: Ben Roy Mottelson of Denmark shared the physics prize for developing the theory of atomic nucleus structure based on that connection
  Fact 0.128: 1975: Leo James Rainwater of the United States shared the physics prize for developing the theory of atomic nucleus structure based on that connection
  Fact 0.129: 1976: Burton Richter of the United States shared the physics prize for pioneering work in discovering a heavy elementary particle of a new kind
  Fact 0.130: 1976: Samuel Chao Chung Ting of the United States shared the physics prize for pioneering work in discovering a heavy elementary particle of a new kind
  Fact 0.131: 1977: Philip Warren Anderson of the United States shared the physics prize for theoretical investigations of the electronic structure of magnetic and disordered systems
  Fact 0.132: 1977: Nevill Francis Mott of the United Kingdom shared the physics prize for theoretical investigations of the electronic structure of magnetic and disordered systems
  Fact 0.133: 1977: John Hasbrouck Van Vleck of the United States shared the physics prize for theoretical investigations of the electronic structure of magnetic and disordered systems
  Fact 0.134: 1978: Pyotr Leonidovich Kapitsa of the Soviet Union shared the physics prize for basic inventions and discoveries in low-temperature physics
  Fact 0.135: 1978: Arno Allan Penzias of the United States shared the physics prize for discovering cosmic microwave background radiation
  Fact 0.136: 1978: Robert Woodrow Wilson of the United States shared the physics prize for discovering cosmic microwave background radiation
  Fact 0.137: 1979: Sheldon Lee Glashow of the United States shared the physics prize for contributions to the unified weak and electromagnetic interaction
  Fact 0.138: 1979: Sheldon Lee Glashow shared the physics prize for predicting the weak neutral current
  Fact 0.139: 1979: Abdus Salam of Pakistan shared the physics prize for contributions to the unified weak and electromagnetic interaction
  Fact 0.140: 1979: Steven Weinberg of the United States shared the physics prize for contributions to the unified weak and electromagnetic interaction
  Fact 0.141: 1980: James Watson Cronin of the United States shared the physics prize for discovering violations of fundamental symmetry principles in the decay of neutral K-mesons
  Fact 0.142: 1980: Val Logsdon Fitch of the United States shared the physics prize for discovering violations of fundamental symmetry principles in the decay of neutral K-mesons
  Fact 0.143: 1981: Nicolaas Bloembergen, listed as the Netherlands and the United States, shared the physics prize for contributions to laser spectroscopy
  Fact 0.144: 1981: Arthur Leonard Schawlow of the United States shared the physics prize for contributions to laser spectroscopy
  Fact 0.145: 1981: Kai Manne Börje Siegbahn of Sweden shared the physics prize for contributions to high-resolution electron spectroscopy
  Fact 0.146: 1982: Kenneth G. Wilson of the United States won the physics prize for his theory of critical phenomena in connection with phase transitions
  Fact 0.147: 1982: Subrahmanyan Chandrasekhar, listed as India and the United States, shared the physics prize for theoretical studies of physical processes important to the structure and evolution of stars
  Fact 0.148: 1982: William Alfred Fowler of the United States shared the physics prize for theoretical and experimental studies of nuclear reactions important in forming the chemical elements
  Fact 0.149: 1984: Carlo Rubbia of Italy shared the physics prize for decisive contributions to the large project that discovered the W and Z field particles
  Fact 0.150: 1984: Simon van der Meer of the Netherlands shared the physics prize for decisive contributions to the large project that discovered the W and Z field particles
  Fact 0.151: 1985: Klaus von Klitzing of West Germany won the physics prize for discovering the quantized Hall effect
  Fact 0.152: 1986: Ernst Ruska of West Germany shared the physics prize for fundamental work in electron optics
  Fact 0.153: 1986: Ernst Ruska shared the physics prize for designing the first electron microscope
  Fact 0.154: 1986: Gerd Binnig of West Germany shared the physics prize for designing the scanning tunneling microscope
  Fact 0.155: 1986: Heinrich Rohrer of Switzerland shared the physics prize for designing the scanning tunneling microscope
  Fact 0.156: 1986: Johannes Georg Bednorz of West Germany shared the physics prize for a breakthrough in discovering superconductivity in ceramic materials
  Fact 0.157: 1986: Karl Alexander Müller of Switzerland shared the physics prize for a breakthrough in discovering superconductivity in ceramic materials
  Fact 0.158: 1988: Leon Max Lederman of the United States shared the physics prize for the neutrino beam method
  Fact 0.159: 1988: Leon Max Lederman shared the physics prize for demonstrating the doublet structure of the leptons through discovering the muon neutrino
  Fact 0.160: 1988: Melvin Schwartz of the United States shared the physics prize for the neutrino beam method and the muon neutrino discovery
  Fact 0.161: 1988: Jack Steinberger of the United States shared the physics prize for the neutrino beam method and the muon neutrino discovery
  Fact 0.162: 1989: Norman Foster Ramsey of the United States shared the physics prize for inventing the separated oscillatory fields method
  Fact 0.163: 1989: Norman Foster Ramsey shared the physics prize for its use in the hydrogen maser and other atomic clocks
  Fact 0.164: 1989: Hans Georg Dehmelt, listed as the United States and Germany, shared the physics prize for developing the ion trap technique
  Fact 0.165: 1989: Wolfgang Paul of West Germany shared the physics prize for developing the ion trap technique
  Fact 0.166: 1990: Jerome I. Friedman of the United States shared the physics prize for pioneering investigations of deep inelastic scattering of electrons on protons and bound neutrons
  Fact 0.167: 1990: Henry Way Kendall of the United States shared the physics prize for pioneering investigations of deep inelastic scattering of electrons on protons and bound neutrons
  Fact 0.168: 1990: Richard E. Taylor of Canada shared the physics prize for pioneering investigations of deep inelastic scattering of electrons on protons and bound neutrons
  Fact 0.169: 1991: Pierre-Gilles de Gennes of France won the physics prize for discovering that methods for order phenomena in simple systems generalize to liquid crystals and polymers
  Fact 0.170: 1992: Georges Charpak, listed as France and Poland, won the physics prize for inventing and developing particle detectors
  Fact 0.171: 1992: Georges Charpak won the physics prize especially for the multiwire proportional chamber
  Fact 0.172: 1993: Russell Alan Hulse of the United States shared the physics prize for discovering a new type of pulsar
  Fact 0.173: 1993: Joseph Hooton Taylor Jr. of the United States shared the physics prize for discovering a new type of pulsar
  Fact 0.174: 1994: Bertram Brockhouse of Canada shared the physics prize for developing neutron spectroscopy
  Fact 0.175: 1994: Bertram Brockhouse shared the physics prize for pioneering contributions to neutron scattering techniques for studies of condensed matter
  Fact 0.176: 1994: Clifford Glenwood Shull of the United States shared the physics prize for developing the neutron diffraction technique
  Fact 0.177: 1994: Clifford Glenwood Shull shared the physics prize for pioneering contributions to neutron scattering techniques for studies of condensed matter
  Fact 0.178: 1995: Martin Lewis Perl of the United States shared the physics prize for discovering the tau lepton
  Fact 0.179: 1995: Martin Lewis Perl shared the physics prize for pioneering experimental contributions to lepton physics
  Fact 0.180: 1995: Frederick Reines of the United States shared the physics prize for detecting the neutrino
  Fact 0.181: 1995: Frederick Reines shared the physics prize for pioneering experimental contributions to lepton physics
  Fact 0.182: 1995: David Morris Lee of the United States shared the physics prize for discovering superfluidity in helium-3
  Fact 0.183: 1995: Douglas D. Osheroff of the United States shared the physics prize for discovering superfluidity in helium-3
  Fact 0.184: 1995: Robert Coleman Richardson of the United States shared the physics prize for discovering superfluidity in helium-3
  Fact 0.185: 1997: Steven Chu of the United States shared the physics prize for developing methods to cool and trap atoms with laser light
  Fact 0.186: 1997: Claude Cohen-Tannoudji of France shared the physics prize for developing methods to cool and trap atoms with laser light
  Fact 0.187: 1997: William Daniel Phillips of the United States shared the physics prize for developing methods to cool and trap atoms with laser light
  Fact 0.188: 1998: Robert B. Laughlin of the United States shared the physics prize for discovering a new form of quantum fluid with fractionally charged excitations
  Fact 0.189: 1998: Horst Ludwig Störmer of Germany shared the physics prize for discovering a new form of quantum fluid with fractionally charged excitations
  Fact 0.190: 1998: Daniel Chee Tsui, listed as the Republic of China and the United States, shared the physics prize for discovering a new form of quantum fluid with fractionally charged excitations
  Fact 0.191: 1999: Gerard 't Hooft of the Netherlands shared the physics prize for elucidating the quantum structure of electroweak interactions
  Fact 0.192: 1999: Martinus J.G. Veltman of the Netherlands shared the physics prize for elucidating the quantum structure of electroweak interactions
  Fact 0.193: 2000: Zhores Ivanovich Alferov of Russia shared the physics prize for developing semiconductor heterostructures used in high-speed and optoelectronics
  Fact 0.194: 2000: Herbert Kroemer of Germany shared the physics prize for developing semiconductor heterostructures used in high-speed and optoelectronics
  Fact 0.195: 2000: Jack St. Clair Kilby of the United States shared the physics prize for his part in the invention of the integrated circuit
  Fact 0.196: 2001: Eric Allin Cornell of the United States shared the physics prize for achieving Bose-Einstein condensation in dilute gases of alkali atoms
  Fact 0.197: 2001: Carl Edwin Wieman of the United States shared the physics prize for early fundamental studies of the properties of the condensates
  Fact 0.198: 2001: Wolfgang Ketterle of Germany shared the physics prize for achieving Bose-Einstein condensation in dilute gases of alkali atoms
  Fact 0.199: 2002: Raymond Davis Jr. of the United States shared the physics prize for pioneering contributions to astrophysics through the detection of cosmic neutrinos
  Fact 0.200: 2002: Masatoshi Koshiba of Japan shared the physics prize for pioneering contributions to astrophysics through the detection of cosmic neutrinos
  Fact 0.201: 2002: Riccardo Giacconi, listed as Italy and the United States, shared the physics prize for pioneering contributions to astrophysics that led to the discovery of cosmic X-ray sources
  Fact 0.202: 2003: Alexei Alexeyevich Abrikosov, listed as Russia and the United States, shared the physics prize for pioneering contributions to the theory of superconductors and superfluids
  Fact 0.203: 2003: Vitaly Lazarevich Ginzburg of Russia shared the physics prize for pioneering contributions to the theory of superconductors and superfluids
  Fact 0.204: 2003: Anthony James Leggett, listed as the United Kingdom and the United States, shared the physics prize for pioneering contributions to the theory of superconductors and superfluids
  Fact 0.205: 2003: David J. Gross of the United States shared the physics prize for discovering asymptotic freedom in the theory of the strong interaction
  Fact 0.206: 2003: Hugh David Politzer of the United States shared the physics prize for discovering asymptotic freedom in the theory of the strong interaction
  Fact 0.207: 2003: Frank Wilczek of the United States shared the physics prize for discovering asymptotic freedom in the theory of the strong interaction
  Fact 0.208: 2005: Roy J. Glauber of the United States won the physics prize for his contribution to the quantum theory of optical coherence
  Fact 0.209: 2005: John L. Hall of the United States shared the physics prize for contributions to laser-based precision spectroscopy, including the optical frequency comb technique
  Fact 0.210: 2005: Theodor W. Hänsch of Germany shared the physics prize for contributions to laser-based precision spectroscopy, including the optical frequency comb technique
  Fact 0.211: 2006: John C. Mather of the United States shared the physics prize for discovering the blackbody form of the cosmic microwave background radiation
  Fact 0.212: 2006: John C. Mather shared the physics prize for discovering the anisotropy of the cosmic microwave background radiation
  Fact 0.213: 2006: George F. Smoot of the United States shared the physics prize for discovering the blackbody form of the cosmic microwave background radiation
  Fact 0.214: 2006: George F. Smoot shared the physics prize for discovering the anisotropy of the cosmic microwave background radiation
  Fact 0.215: 2007: Albert Fert of France shared the physics prize for discovering giant magnetoresistance
  Fact 0.216: 2007: Peter Grünberg of Germany shared the physics prize for discovering giant magnetoresistance
  Fact 0.217: 2008: Makoto Kobayashi of Japan shared the physics prize for discovering the origin of the broken symmetry that predicts at least three families of quarks in nature
  Fact 0.218: 2008: Toshihide Maskawa of Japan shared the physics prize for discovering the origin of the broken symmetry that predicts at least three families of quarks in nature
  Fact 0.219: 2008: Yoichiro Nambu, listed as Japan and the United States, shared the physics prize for discovering the mechanism of spontaneous broken symmetry in subatomic physics
  Fact 0.220: 2009: Charles K. Kao, listed as Hong Kong, the United Kingdom and the United States, shared the physics prize for groundbreaking achievements concerning light transmission in fibers for optical communication
  Fact 0.221: 2009: Willard S. Boyle, listed as Canada and the United States, shared the physics prize for inventing an imaging semiconductor circuit, the CCD sensor
  Fact 0.222: 2009: George E. Smith of the United States shared the physics prize for inventing an imaging semiconductor circuit, the CCD sensor
  Fact 0.223: 2010: Andre Geim, listed as Russia, the United Kingdom and the Netherlands, shared the physics prize for groundbreaking experiments regarding the two-dimensional material graphene
  Fact 0.224: 2010: Konstantin Novoselov, listed as Russia and the United Kingdom, shared the physics prize for groundbreaking experiments regarding the two-dimensional material graphene
  Fact 0.225: 2011: Saul Perlmutter of the United States shared the physics prize for discovering the accelerating expansion of the Universe through observations of distant supernovae
  Fact 0.226: 2011: Brian P. Schmidt, listed as Australia and the United States, shared the physics prize for discovering the accelerating expansion of the Universe through observations of distant supernovae
  Fact 0.227: 2011: Adam G. Riess of the United States shared the physics prize for discovering the accelerating expansion of the Universe through observations of distant supernovae
  Fact 0.228: 2012: Serge Haroche of France shared the physics prize for ground-breaking experimental methods that enable measuring and manipulating individual quantum systems
  Fact 0.229: 2012: David J. Wineland of the United States shared the physics prize for ground-breaking experimental methods that enable measuring and manipulating individual quantum systems
  Fact 0.230: 2013: François Englert of Belgium shared the physics prize for the theoretical discovery of a mechanism explaining the origin of mass of subatomic particles
  Fact 0.231: 2013: Peter Higgs of the United Kingdom shared the physics prize for the theoretical discovery of a mechanism explaining the origin of mass of subatomic particles
  Fact 0.232: 2014: Isamu Akasaki of Japan shared the physics prize for inventing efficient blue light-emitting diodes
  Fact 0.233: 2014: Hiroshi Amano of Japan shared the physics prize for inventing efficient blue light-emitting diodes
  Fact 0.234: 2014: Shuji Nakamura, listed as Japan and the United States, shared the physics prize for inventing efficient blue light-emitting diodes
  Fact 0.235: 2015: Takaaki Kajita of Japan shared the physics prize for discovering neutrino oscillations, which shows that neutrinos have mass
  Fact 0.236: 2015: Arthur B. McDonald of Canada shared the physics prize for discovering neutrino oscillations, which shows that neutrinos have mass
  Fact 0.237: 2016: David J. Thouless, listed as the United Kingdom and the United States, shared the physics prize for theoretical discoveries of topological phase transitions and topological phases of matter
  Fact 0.238: 2016: F. Duncan M. Haldane, listed as the United Kingdom and the United States, shared the physics prize for theoretical discoveries of topological phase transitions and topological phases of matter
  Fact 0.239: 2016: John M. Kosterlitz, listed as the United Kingdom and the United States, shared the physics prize for theoretical discoveries of topological phase transitions and topological phases of matter
  Fact 0.240: 2017: Rainer Weiss, listed as Germany and the United States, shared the physics prize for decisive contributions to the LIGO detector and the observation of gravitational waves
  Fact 0.241: 2017: Kip Thorne of the United States shared the physics prize for decisive contributions to the LIGO detector and the observation of gravitational waves
  Fact 0.242: 2017: Barry Barish of the United States shared the physics prize for decisive contributions to the LIGO detector and the observation of gravitational waves
Sentence 1: The first Nobel Prize in Physics was awarded in 1901 to Wilhelm Conrad Röntgen , of Germany , who received 150,782 SEK , which is equal to 7,731,004 SEK in December 2007 . John Bardeen is the only laureate to win the prize twice -- in 1956 and 1972 . Maria Skłodowska - Curie also won two Nobel Prizes , for physics in 1903 and chemistry in 1911 . William Lawrence Bragg was , until October 2014 , the youngest ever Nobel laureate ; he won the prize in 1915 at the age of 25 . Two women have won the prize : Curie and Maria Goeppert - Mayer ( 1963 ) . As of 2017 , the prize has been awarded to 206 individuals . There have been six years in which the Nobel Prize in Physics was not awarded ( 1916 , 1931 , 1934 , 1940 -- 1942 ) .
  Fact 1.0: The first Nobel Prize in Physics was awarded in 1901
  Fact 1.1: The first Nobel Prize in Physics went to Wilhelm Conrad Röntgen of Germany
  Fact 1.2: Wilhelm Conrad Röntgen received 150,782 SEK
  Fact 1.3: 150,782 SEK is equal to 7,731,004 SEK in December 2007
  Fact 1.4: John Bardeen is the only laureate to win the prize twice
  Fact 1.5: John Bardeen won the prize in 1956 and in 1972
  Fact 1.6: Maria Skłodowska-Curie also won two Nobel Prizes
  Fact 1.7: Maria Skłodowska-Curie won the physics prize in 1903
  Fact 1.8: Maria Skłodowska-Curie won the chemistry prize in 1911
  Fact 1.9: William Lawrence Bragg was, until October 2014, the youngest ever Nobel laureate
  Fact 1.10: William Lawrence Bragg won the prize in 1915 at the age of 25
  Fact 1.11: Two women have won the prize: Curie and Maria Goeppert-Mayer
  Fact 1.12: Maria Goeppert-Mayer won the prize in 1963
  Fact 1.13: As of 2017, the prize has been awarded to 206 individuals
  Fact 1.14: There have been six years in which the Nobel Prize in Physics was not awarded: 1916, 1931, 1934, 1940, 1941 and 1942

Retrieved items:
<item 1>
List of Nobel laureates in Physics
Jump up ^ `` The Nobel Prize in Physics 2016 '' . Nobel Foundation . Retrieved 2016 - 10 - 04 . Jump up ^ `` The Nobel Prize in Physics 2017 '' . Nobel
Foundation . Retrieved 2017 - 10 - 03 . Sources ( edit ) `` All Nobel Laureates in Physics '' . Nobel Foundation . Retrieved 2008 - 10 - 08 . External links (
edit ) Wikimedia Commons has media related to Nobel laureates in Physics . Official website of the Royal Swedish Academy of Sciences Official website of the
Nobel Foundation Laureates of the Nobel Prize in Physics 1901 -- 1925 1901 Röntgen 1902 Lorentz / Zeeman 1903 Becquerel / P. Curie / M. Curie 1904 Rayleigh 1905
Lenard 1906 J.J.
</item 1>

<item 2>
List of Nobel laureates in Physics
including , inter alia , the prediction of the weak neutral current '' Abdus Salam Pakistan Steven Weinberg United States 1980 James Watson Cronin United States
`` for the discovery of violations of fundamental symmetry principles in the decay of neutral K - mesons '' Val Logsdon Fitch United States 1981 Nicolaas
Bloembergen Netherlands United States `` for their contribution to the development of laser spectroscopy '' Arthur Leonard Schawlow United States Kai Manne
Börje Siegbahn Sweden `` for his contribution to the development of high - resolution electron spectroscopy '' 1982 Kenneth G. Wilson United States `` for his
theory for critical phenomena in connection with phase transitions '' Subrahmanyan Chandrasekhar India United States `` for his theoretical studies of the
physical processes of importance to the structure and evolution of the stars '' William Alfred Fowler United States `` for his theoretical and experimental
studies of the nuclear reactions of importance in the formation of the chemical elements in the universe '' 1984 Carlo Rubbia Italy `` for their decisive
contributions to the large project , which led to the discovery of the field particles W and Z ,
</item 2>

<item 3>
List of Nobel laureates in Physics
Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1957 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The
Nobel Prize in Physics 1958 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1959 '' . Nobel Foundation . Retrieved
2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1960 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . ^ Jump up to : `` The Nobel Prize in Physics
1961 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1962 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . ^ Jump
up to : `` The Nobel Prize in Physics 1963 '' . Nobel Foundation .
</item 3>

<item 4>
List of Nobel laureates in Physics
concerning the structure of the nucleons '' Rudolf Ludwig Mössbauer West Germany `` for his researches concerning the resonance absorption of gamma radiation
and his discovery in this connection of the effect which bears his name '' 1962 Lev Davidovich Landau Soviet Union `` for his pioneering theories for condensed
matter , especially liquid helium '' 1963 Eugene Paul Wigner Hungary United States `` for his contributions to the theory of the atomic nucleus and the
elementary particles , particularly through the discovery and application of fundamental symmetry principles '' Maria Goeppert - Mayer United States `` for
their discoveries concerning nuclear shell structure '' J. Hans D. Jensen West Germany 1964 Nicolay Gennadiyevich Basov Soviet Union `` for fundamental work in
the field of quantum electronics , which has led to the construction of oscillators and amplifiers based on the maser -- laser principle '' Alexander Prokhorov
Soviet Union Charles Hard Townes United States 1965 Richard Phillips Feynman United States `` for their fundamental work in quantum electrodynamics ( QED ) ,
</item 4>

<item 5>
List of Nobel laureates in Physics
'' David J. Wineland United States 2013 François Englert Belgium `` for the theoretical discovery of a mechanism that contributes to our understanding of the
origin of mass of subatomic particles , and which recently was confirmed through the discovery of the predicted fundamental particle , by the ATLAS and CMS
experiments at CERN 's Large Hadron Collider '' Peter Higgs United Kingdom 2014 Isamu Akasaki Japan `` for the invention of efficient blue light - emitting
diodes which has enabled bright and energy - saving white light sources '' Hiroshi Amano Japan Shuji Nakamura Japan United States 2015 Takaaki Kajita Japan ``
for the discovery of neutrino oscillations , which shows that neutrinos have mass '' Arthur B. McDonald Canada 2016 David J. Thouless United Kingdom United
States `` for theoretical discoveries of topological phase transitions and topological phases of matter '' F. Duncan M. Haldane United Kingdom United States
John M.
</item 5>

<item 6>
List of Nobel laureates in Physics
Jump up ^ `` The Nobel Prize in Physics 1943 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1944 '' . Nobel
Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1945 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel
Prize in Physics 1946 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1947 '' . Nobel Foundation . Retrieved 2008 -
10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1948 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1949 '' .
Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1950 '' .
</item 6>

<item 7>
List of Nobel laureates in Physics
Siegbahn 1982 K. Wilson 1983 Chandrasekhar / Fowler 1984 Rubbia / Van der Meer 1985 von Klitzing 1986 Ruska / Binnig / Rohrer 1987 Bednorz / Müller 1988
Lederman / Schwartz / Steinberger 1989 Ramsey / Dehmelt / Paul 1990 Friedman / Kendall / R. Taylor 1991 de Gennes 1992 Charpak 1993 Hulse / J. Taylor 1994
Brockhouse / Shull 1995 Perl / Reines 1996 D. Lee / Osheroff / R. Richardson 1997 Chu / Cohen - Tannoudji / Phillips 1998 Laughlin / Störmer / Tsui 1999 ' t
Hooft / Veltman 2000 Alferov / Kroemer / Kilby 2001 -- present 2001 Cornell / Ketterle / Wieman 2002 Davis / Koshiba / Giacconi 2003 Abrikosov / Ginzburg /
Leggett 2004 Gross / Politzer / Wilczek 2005 Glauber / Hall / Hänsch
</item 7>

<item 8>
List of Nobel laureates in Physics
Yang / T.D. Lee 1958 Cherenkov / Frank / Tamm 1959 Segrè / Chamberlain 1960 Glaser 1961 Hofstadter / Mössbauer 1962 Landau 1963 Wigner / Goeppert - Mayer /
Jensen 1964 Townes / Basov / Prokhorov 1965 Tomonaga / Schwinger / Feynman 1966 Kastler 1967 Bethe 1968 Alvarez 1969 Gell - Mann 1970 Alfvén / Néel 1971 Gabor
1972 Bardeen / Cooper / Schrieffer 1973 Esaki / Giaever / Josephson 1974 Ryle / Hewish 1975 A. Bohr / Mottelson / Rainwater 1976 -- 2000 1976 Richter / Ting
1977 P.W. Anderson / Mott / Van Vleck 1978 Kapitsa / Penzias / R. Wilson 1979 Glashow / Salam / Weinberg 1980 Cronin / Fitch 1981 Bloembergen / Schawlow / K.
</item 8>

<item 9>
List of Nobel laureates in Physics
Contents ( hide ) 1 Statistics 2 Laureates 3 See also 4 References 4.1 Notes 4.2 Citations 4.3 Sources 5 External links Statistics ( edit ) The first Nobel
Prize in Physics was awarded in 1901 to Wilhelm Conrad Röntgen , of Germany , who received 150,782 SEK , which is equal to 7,731,004 SEK in December 2007 . John
Bardeen is the only laureate to win the prize twice -- in 1956 and 1972 . Maria Skłodowska - Curie also won two Nobel Prizes , for physics in 1903 and chemistry
in 1911 . William Lawrence Bragg was , until October 2014 , the youngest ever Nobel laureate ; he won the prize in 1915 at the age of 25 . Two women have won
the prize : Curie and Maria Goeppert - Mayer ( 1963 ) . As of 2017 , the prize has been awarded to 206 individuals .
</item 9>

<item 10>
List of Nobel laureates in Physics
Anderson 1937 Davisson / G.P. Thomson 1938 Fermi 1939 Lawrence 1940 1941 1942 1943 Stern 1944 Rabi 1945 Pauli 1946 Bridgman 1947 Appleton 1948 Blackett 1949
Yukawa 1950 Powell 1951 -- 1975 1951 Cockcroft / Walton 1952 Bloch / Purcell 1953 Zernike 1954 Born / Bothe 1955 Lamb / Kusch 1956 Shockley / Bardeen / Brattain
1957 C.N. Yang / T.D.
</item 10>

<item 11>
List of Nobel laureates in Physics
Thomson 1907 Michelson 1908 Lippmann 1909 Marconi / Braun 1910 Van der Waals 1911 Wien 1912 Dalén 1913 Kamerlingh Onnes 1914 Laue 1915 W.L. Bragg / W.H. Bragg
1916 1917 Barkla 1918 Planck 1919 Stark 1920 Guillaume 1921 Einstein 1922 N. Bohr 1923 Millikan 1924 M. Siegbahn 1925 Franck / Hertz 1926 -- 1950 1926 Perrin
1927 Compton / C. Wilson 1928 O. Richardson 1929 De Broglie 1930 Raman 1931 1932 Heisenberg 1933 Schrödinger / Dirac 1934 1935 Chadwick 1936 Hess / C.D.
Anderson 1937 Davisson / G.P.
</item 11>

<item 12>
List of Nobel laureates in Physics
Jump up ^ `` The Nobel Prize in Physics 1918 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1919 '' . Nobel
Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1920 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel
Prize in Physics 1921 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1922 '' . Nobel Foundation . Retrieved 2008 -
10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1923 '' . Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1924 '' .
Nobel Foundation . Retrieved 2008 - 10 - 09 . Jump up ^ `` The Nobel Prize in Physics 1925 '' .
</item 12>

<item 13>
List of Nobel laureates in Physics
As of 2017 , the prize has been awarded to 206 individuals . There have been six years in which the Nobel Prize in Physics was not awarded ( 1916 , 1931 , 1934
, 1940 -- 1942 ) . Laureates ( edit ) Year Laureate Country Rationale 1901 Wilhelm Conrad Röntgen Germany `` in recognition of the extraordinary services he has
rendered by the discovery of the remarkable rays subsequently named after him '' 1902 Hendrik Lorentz Netherlands `` in recognition of the extraordinary service
they rendered by their researches into the influence of magnetism upon radiation phenomena '' Pieter Zeeman Netherlands 1903 Antoine Henri Becquerel France ``
for his discovery of spontaneous radioactivity '' Pierre Curie France `` for their joint researches on the radiation phenomena discovered by Professor Henri
Becquerel '' Maria Skłodowska - Curie Poland France 1904 Lord Rayleigh United Kingdom `` for his investigations of the densities of the most important gases and
for his discovery of argon in connection with these studies '' 1905 Philipp Eduard Anton von Lenard Austria - Hungary Germany `` for his work on cathode rays ''
1906 Joseph
</item 13>

<item 14>
List of Nobel laureates in Physics
in particular of the aperture synthesis technique , and Hewish for his decisive role in the discovery of pulsars '' Antony Hewish United Kingdom Aage Bohr
Denmark `` for the discovery of the connection between collective motion and particle motion in atomic nuclei and the development of the theory of the structure
of the atomic nucleus based on this connection '' Ben Roy Mottelson Denmark Leo James Rainwater United States 1976 Burton Richter United States `` for their
pioneering work in the discovery of a heavy elementary particle of a new kind '' Samuel Chao Chung Ting United States 1977 Philip Warren Anderson United States
`` for their fundamental theoretical investigations of the electronic structure of magnetic and disordered systems '' Nevill Francis Mott United Kingdom John
Hasbrouck Van Vleck United States 1978 Pyotr Leonidovich Kapitsa Soviet Union `` for his basic inventions and discoveries in the area of low - temperature
physics '' Arno Allan Penzias United States `` for their discovery of cosmic microwave background radiation '' Robert Woodrow Wilson United States 1979 Sheldon
Lee Glashow United States `` for their contributions to the theory of the unified weak and electromagnetic interaction between elementary particles , including
, inter alia ,
</item 14>

<item 15>
List of Nobel laureates in Physics
Gross / Politzer / Wilczek 2005 Glauber / Hall / Hänsch 2006 Mather / Smoot 2007 Fert / Grünberg 2008 Nambu / Kobayashi / Maskawa 2009 Kao / Boyle / Smith 2010
Geim / Novoselov 2011 Perlmutter / Riess / Schmidt 2012 Wineland / Haroche 2013 Englert / Higgs 2014 Akasaki / Amano / Nakamura 2015 Kajita / McDonald 2016
Thouless / Haldane / Kosterlitz 2017 Weiss / Barish / Thorne Nobel Prizes Lists of Nobel laureates Prizes Chemistry Economics Literature Peace Physics
Physiology or Medicine Laureates by subject Chemistry Economics Literature Peace Physics Physiology or Medicine by criterion African Arab Asian Black Female
Latino and Hispanic Jewish by country Argentine Australian Belgian Bengali Chinese Danish Hungarian Indian Israeli Italian Japanese Korean Liberian Polish
Portuguese Romanian Russian Spanish Swedish Turkish Welsh by religion Christian Jewish Muslim Non-religious by year By year by university affiliation University
affiliation by occupation Head of Government and State Committees and organisations Nobel Foundation Nobel Committees Chemistry Economics Physics Physiology or
Medicine Norwegian Nobel Committee
</item 15>

<item 16>
List of Nobel laureates in Physics
This information may not necessarily reflect the recipient 's birthplace or citizenship . ^ C. The citation for each award is quoted ( not always in full ) from
nobelprize.org , the official website of the Nobel Foundation . The links in this column are to articles ( or sections of articles ) on the history and areas of
physics for which the awards were presented . The links are intended only as a guide and explanation . For a full account of the work done by each Nobel
laureate , please see the biography articles linked from the name column . Citations ( edit ) Jump up ^ `` Alfred Nobel -- The Man Behind the Nobel Prize '' .
Nobel Foundation . Retrieved 2008 - 10 - 29 . Jump up ^ `` The Nobel Prize Awarders '' . Nobel Foundation . Archived from the original on 2008 - 10 - 15 .
Retrieved 2008 - 10 - 29 . Jump up ^ `` The Nobel Prize Award Ceremonies '' . Nobel Foundation . Archived from the original on 2008 - 08 - 22 .
</item 16>

<item 17>
List of Nobel laureates in Physics
concerning the fine structure of the hydrogen spectrum '' Polykarp Kusch United States Germany `` for his precision determination of the magnetic moment of the
electron '' 1956 John Bardeen United States `` for their researches on semiconductors and their discovery of the transistor effect '' Walter Houser Brattain
United States William Bradford Shockley United States 1957 Tsung - Dao Lee Republic of China `` for their penetrating investigation of the so - called parity
laws which has led to important discoveries regarding the elementary particles '' Chen Ning Yang Republic of China 1958 Pavel Alekseyevich Cherenkov Soviet
Union `` for the discovery and the interpretation of the Cherenkov effect '' Ilya Frank Soviet Union Igor Yevgenyevich Tamm Soviet Union 1959 Emilio Gino Segrè
Italy United States `` for their discovery of the antiproton '' Owen Chamberlain United States 1960 Donald Arthur Glaser United States `` for the invention of
the bubble chamber '' 1961 Robert Hofstadter United States `` for his pioneering studies of electron scattering in atomic nuclei and for his thereby achieved
discoveries concerning the structure of the nucleons '' Rudolf Ludwig Mössbauer West Germany `` for his
</item 17>

<item 18>
List of Nobel laureates in Physics
Smoot United States 2007 Albert Fert France `` for the discovery of giant magnetoresistance '' Peter Grünberg Germany 2008 Makoto Kobayashi Japan `` for the
discovery of the origin of the broken symmetry which predicts the existence of at least three families of quarks in nature '' Toshihide Maskawa Japan Yoichiro
Nambu Japan United States `` for the discovery of the mechanism of spontaneous broken symmetry in subatomic physics '' 2009 Charles K. Kao Hong Kong United
Kingdom United States `` for groundbreaking achievements concerning the transmission of light in fibers for optical communication '' Willard S. Boyle Canada
United States `` for the invention of an imaging semiconductor circuit -- the CCD sensor '' George E. Smith United States Andre Geim Russia United Kingdom
Netherlands `` for groundbreaking experiments regarding the two - dimensional material graphene '' Konstantin Novoselov Russia United Kingdom 2011 Saul
Perlmutter United States `` for the discovery of the accelerating expansion of the Universe through observations of distant supernovae '' Brian P. Schmidt
Australia United States Adam G. Riess United States 2012 Serge Haroche France `` for ground - breaking experimental methods that enable measuring and
manipulation of individual quantum systems . ''
</item 18>

<item 19>
List of Nobel laureates in Physics
Claude Cohen - Tannoudji France William Daniel Phillips United States 1998 Robert B. Laughlin United States `` for their discovery of a new form of quantum
fluid with fractionally charged excitations '' Horst Ludwig Störmer Germany Daniel Chee Tsui Republic of China United States 1999 Gerard ' t Hooft Netherlands
`` for elucidating the quantum structure of electroweak interactions in physics '' Martinus J.G. Veltman Netherlands 2000 Zhores Ivanovich Alferov Russia `` for
developing semiconductor heterostructures used in high - speed - and optoelectronics '' Herbert Kroemer Germany Jack St. Clair Kilby United States `` for his
part in the invention of the integrated circuit '' 2001 Eric Allin Cornell United States `` for the achievement of Bose -- Einstein condensation in dilute gases
of alkali atoms , and for early fundamental studies of the properties of the condensates '' Carl Edwin Wieman United States Wolfgang Ketterle Germany 2002
Raymond Davis , Jr . United States `` for pioneering contributions to astrophysics ,
</item 19>

<item 20>
List of Nobel laureates in Physics
List of Nobel laureates in Physics - wikipedia List of Nobel laureates in Physics Jump to : navigation , search Front side ( obverse ) of the Nobel Prize Medal
for Physics presented to Edward Victor Appleton in 1947 The Nobel Prize in Physics ( Swedish : Nobelpriset i fysik ) is awarded annually by the Royal Swedish
Academy of Sciences to scientists in the various fields of physics . It is one of the five Nobel Prizes established by the 1895 will of Alfred Nobel ( who died
in 1896 ) , awarded for outstanding contributions in physics . As dictated by Nobel 's will , the award is administered by the Nobel Foundation and awarded by a
committee that consists of five members elected by the Royal Swedish Academy of Sciences . The award is presented in Stockholm at an annual ceremony on December
10 , the anniversary of Nobel 's death . Each recipient receives a medal , a diploma and a monetary award prize that has varied throughout the years .
</item 20>
=== END ITEM id=86816fd5db2dcd57 ===

=== ITEM id=7b7947c546743f24 ===
Gold sentences and facts:
Sentence 0: Scott Richard Weiland ( ; born Scott Richard Kline; October 27, 1967 – December 3, 2015) was an American musician, singer and songwriter.
  Fact 0.0: Scott Richard Weiland was born Scott Richard Kline.
  Fact 0.1: Scott Richard Weiland was born on October 27, 1967.
  Fact 0.2: Scott Richard Weiland's date range ends on December 3, 2015.
  Fact 0.3: Scott Richard Weiland was an American musician.
  Fact 0.4: Scott Richard Weiland was an American singer.
  Fact 0.5: Scott Richard Weiland was an American songwriter.
Sentence 1: Richard Willis Hawley (born 17 January 1967) is an English guitarist, singer-songwriter and producer.
  Fact 1.0: Richard Willis Hawley was born on 17 January 1967.
  Fact 1.1: Richard Willis Hawley is English.
  Fact 1.2: Richard Willis Hawley is a guitarist.
  Fact 1.3: Richard Willis Hawley is a singer-songwriter.
  Fact 1.4: Richard Willis Hawley is a producer.

Retrieved items:
<item 1>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 1>

<item 2>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 2>

<item 3>
Graph query row:
person: Scott Weiland
occupation: rock singer
</item 3>

<item 4>
George Thorogood
George Thorogood (born February 24, 1950) is an American musician, singer and songwriter from Wilmington, Delaware.

 His "high-energy boogie-blues" sound became a staple of 1980s rock radio, with hits like his original songs "Bad to the Bone" and "I Drink Alone".

 He has also helped popularize older songs by American icons, such as "Move It on Over", "Who Do You Love?

", and "House Rent Boogie/One Bourbon, One Scotch, One Beer", which became staples of classic rock radio.
</item 4>

<item 5>
Standing at the Sky's Edge
Standing at the Sky's Edge is the seventh studio album from English musician Richard Hawley, released in the UK on 7 May 2012 and in the US on 28 August 2012.

 The album is markedly different from Hawley's previous efforts, often relinquishing softer instrumentation in favour of squalling guitars.

 As with all of Hawley's previous albums, the title obliquely refers to a location in his native city of Sheffield, in this case Skye Edge, a hillside area with
views over the city centre and formerly known for its crime-ridden estates but largely redeveloped in the mid-2000s.
</item 5>

<item 6>
Bill Scott (author)
William Neville "Bill" Scott OAM (4 October 1923 – 22 December 2005) was an Australian author, folklorist, songwriter, poet and a collector of bush ballads and
Australian folk history.

 He has published anthologies of Australian bush songs, including the best selling book "The Complete Book of Australian Folklore" published in 1976.

 He was awarded the Order of Australia in 1992 for his contributions to folklore, folk music and Australian literature.

 He was considered a living treasure and his anthologies of songs and his donated collections continue his legacy.
</item 6>

<item 7>
Tony Hiller
Anthony Toby "Tony" Hiller (born 30 July 1927) is a British songwriter.

 He began his musical career as a member of the song and dance duo The Hiller Brothers, sharing the stage with his brother Irving.

 The Hiller Brothers appeared with many artists of the time including Alma Cogan, Tommy Cooper, Val Doonican, Matt Monro, The Shadows, Bernard Manning, Kathy
Kirby, Roger Whittaker, Rip Taylor, Gene Vincent, Lance Percival, Tessie O'Shea, Frank Ifield, Deep River Boys, The Dallas Boys, Clark Brothers, Paul Melba and
Ray Burns.
</item 7>

<item 8>
John Scott Whiteley
John Scott Whiteley (born 1950) is an English organist and composer.

 He has performed extensively around the world and since 1985 has undertaken an annual tour of the USA.

 He has performed in most major UK Cathedrals and concert halls, and was Assistant Organist and later Organist and Director of the Girls' choir at York Minster
between 1975 and 2010.

 He is currently Organist Emeritus of York Minster.
</item 8>

<item 9>
A Compilation of Scott Weiland Cover Songs
A Compilation of Scott Weiland Cover Songs is a compilation album and third solo studio album by Stone Temple Pilots frontman Scott Weiland, released on August
30, 2011.

 The album consists entirely of cover songs, featuring an array of covers of artists that inspired Weiland, such as David Bowie, The Beatles, The Rolling
Stones, and The Smiths.

 The album was originally set to be released together with Weiland's memoir "Not Dead & Not for Sale" but Weiland decided later to release the album by itself
exclusively in digital format.
</item 9>

<item 10>
Richard Hawley
Richard Willis Hawley (born 17 January 1967) is an English guitarist, singer-songwriter and producer.

 After his first band Treebound Story (formed while he was still at school) broke up, Hawley found success as a member of Britpop band Longpigs in the 1990s.

 After that group broke up in 2000, he later joined the band Pulp, led by his friend Jarvis Cocker, for a short time.

 As a solo musician, Hawley has released seven studio albums.

 He has been nominated for a Mercury prize twice and once for a Brit Award.

 He has collaborated with Lisa Marie Presley, Arctic Monkeys, Manic Street Preachers and Paul Weller.
</item 10>

<item 11>
Peter Wichers
Peter Wichers is best known as one of the founding members of Swedish melodic death metal band, Soilwork.

 From 1995 until late 2005, when he announced his departure from the band, he was known as the lead guitarist and also a songwriter, especially on their
"Stabbing the Drama" album., He rejoined Soilwork in 2008 and played on 2010s The Panic Broadcast and in June 2012 he quit Soilwork for the second time.

 After leaving Soilwork, he filled in for Adam Dutkiewicz when he was injured on Killswitch Engage's European tour.

 More recently, he has collaborated with singers from across the melodic death metal genre including Anders Fridén, former band mate Björn "Speed" Strid and
John Bush (vocalist of Anthrax) to make a CD much in the same style as "Roadrunner United", entitled "Nuclear Blast All-Stars".

 He also co-wrote Warrel Dane's solo record "Praises to the War Machine".
</item 11>

<item 12>
Scott Weiland and the Wildabouts
Scott Weiland and the Wildabouts (sometimes billed simply as The Wildabouts) were a rock and roll band formed sometime around 2012 by former Stone Temple Pilots
and Velvet Revolver lead singer Scott Weiland, along with bassist Tommy Baker, guitarist Jeremy Brown, and multi-instrumentalist Doug Grean.

 The Wildabouts were marred with several roster changes (including the death of guitarist Jeremy Brown) and ultimately disbanded after Weiland's sudden death on
a tour bus in late 2015.
</item 12>

<item 13>
&quot;Happy&quot; in Galoshes
"Happy" in Galoshes is the second solo album by American rock singer Scott Weiland.

 Weiland, known for his roles as the lead singer in Stone Temple Pilots and Velvet Revolver, released his first album, "12 Bar Blues" in 1998.

 Ten years later, ""Happy" in Galoshes" served as the official follow-up.

 Two versions have been released, a single disc and double disc deluxe version—the deluxe edition offers a second disc of 10 extra tracks.

 The album was released November 25, 2008 on Weiland's own Softdrive Records.

 Produced by Doug Grean and Scott Weiland, with select tracks recorded by Steve Albini, the album features guest appearances by Paul Oakenfold and No Doubt
members Adrian Young, Tony Kanal, and Tom Dumont.

 Oakenfold appears on a cover of David Bowie's "Fame."

 Weiland has cited Bowie as one of his main influences.
</item 13>

<item 14>
Hugh Whitaker
Hugh Whitaker (born 18 May 1961) is an English musician and the former drummer for the British indie rock band The Housemartins.

 He replaced original drummer Chris Lang and drummed for the band's first album, "London 0 Hull 4", and its attendant single releases.

 He left the band before the recording of their second album, "The People Who Grinned Themselves to Death".

 Whitaker left the band on amicable terms and even participated in the promotional video for the band's first single without him, "Five Get Over Excited",
wherein he was kidnapped by his replacement, Dave Hemingway, and locked in a hessian sack.
</item 14>

<item 15>
Scott Weiland
Scott Richard Weiland ( ; born Scott Richard Kline; October 27, 1967 – December 3, 2015) was an American musician, singer and songwriter.

 During a career spanning three decades, Weiland was best known as the lead singer of the band Stone Temple Pilots from 1989 to 2002 and 2008 to 2013.

 He was also a member of supergroup Velvet Revolver from 2003 to 2008 and recorded one album with another supergroup, Art of Anarchy.

 He established himself as a solo artist as well, releasing three studio albums, two cover albums, and collaborations with several other musicians throughout
his career.
</item 15>

<item 16>
Clinton Walker
Clinton Walker (born 1957) is an Australian writer, best known for his works on popular music but with a broader interest in social and cultural history and
theory.

 Sydney's "Sun-Herald" has called him "our best chronicler of Australian grass-roots culture."

 He has always been ahead of the curve.

 As "Rhythms" magazine said in 2015, "Like many of Walker’s projects, "Buried Country" was at least a decade ahead of its time," and as such he is remarkable as
a critic who has exerted a pro-active impact on Australian music and its development; groundbreaking books like "Inner City Sound" (1981) and "Buried Country"
(2000) especially have informed and inspired successive generations of musicians.

 Similarly, while he found best-selling success as Bon Scott's biographer, Walker's non-music books like "Football Life" (1998) and "Golden Miles" (2005) have
innovatively offered an appreciation of subjects hitherto hardly deemed worthy of serious consideration.
</item 16>

<item 17>
Late Night Final
Late Night Final is the second studio album (and first full-length album after the mini-album "Richard Hawley" released six months earlier) from musician
Richard Hawley, released in the UK in October 2001 by Setanta Records.

 Named after the cry of vendors selling the "Sheffield Star" evening newspaper on the streets of his home city, it was released to positive reviews.

 A single, "Baby, You're My Light" was released from the album in February 2002, reaching #81 in the UK singles chart.
</item 17>

<item 18>
Souther–Hillman–Furay Band
The Souther Hillman Furay Band (SHF) was a country rock supergroup led by singer-songwriters Richie Furay (Buffalo Springfield, Poco), Chris Hillman (The Byrds,
The Flying Burrito Brothers, Manassas), and J.D. Souther (Longbranch Pennywhistle, noted songwriter for Linda Ronstadt and the Eagles).

 The band recorded two albums during the 1970s before breaking up due to disagreements between the members.
</item 18>

<item 19>
Graph query row:
person: Richard Hawley
occupation: ['guitarist', 'singer-songwriter', 'producer', 'solo musician']
</item 19>

<item 20>
Truelove's Gutter
Truelove's Gutter is the sixth studio album from musician Richard Hawley, released on 21 September 2009 in the UK and on 22 September 2009 in the US.

 The album title refers to an ancient street in Hawley's native Sheffield, now thought to be the location of present-day Castle Street, which was allegedly
named after 18th-century innkeeper Thomas Truelove, who used charge local people to dump their rubbish in the gutter in the street that then flowed down to the
River Don.

 Thematically, "Truelove's Gutter" is Richard's darkest album to date.

 Richard told the BBC that the album was inspired by particularly dark periods in his life and those of others.

 The album features some uncommon instrumentation, such as the waterphone, megabass, and cristal baschet.
</item 20>
=== END ITEM id=7b7947c546743f24 ===

=== ITEM id=ba3dd9fb5952cd9c ===
Gold sentences and facts:
Sentence 0: Dogo Cubano also known as the Cuban Mastiff, Cuban Dogo and Cuban Dogge is an extinct dog breed from Cuba.
  Fact 0.0: The Dogo Cubano is also known as the Cuban Mastiff.
  Fact 0.1: The Dogo Cubano is also known as the Cuban Dogo.
  Fact 0.2: The Dogo Cubano is also known as the Cuban Dogge.
  Fact 0.3: The Dogo Cubano is an extinct dog breed.
  Fact 0.4: The Dogo Cubano is a dog breed from Cuba.
Sentence 1: The Dutch Shepherd is a herding dog of Dutch origin.
  Fact 1.0: The Dutch Shepherd is a herding dog.
  Fact 1.1: The Dutch Shepherd is a herding dog of Dutch origin.

Retrieved items:
<item 1>
Guatemalan Dogo
Guatemalan Dogo ("Dogo Guatemalteco"), formerly known as the Guatemalan Bull Terrier ("Bullterrier Guatemalteco"), and Guatemalan Mastiff, is a Molosser-type
dog breed originating in Guatemala.

 It is neither recognized by the Fédération Cynologique Internationale (FCI) nor the American Kennel Club (AKC).

 However, it has the official national recognition of the Asociación Canofila Guatemalteca (ACANGUA) where it belongs to the Group 2.2.1 - Mastiffs.

 As the unique breed originating in Guatemala, it is also the national dog of the country.

 Nowadays it has spread to various other countries, such as the USA.
</item 1>

<item 2>
Greater Swiss Mountain Dog
The Greater Swiss Mountain Dog (German: "Grosser Schweizer Sennenhund" or French: "Grand Bouvier Suisse" ) is a dog breed which was developed in the Swiss Alps.

 The name "Sennenhund" refers to people called "Senn" or "Senner", dairymen and herders in the Swiss Alps.

 Greater Swiss Mountain Dogs are almost certainly the result of indigenous dogs mating with large mastiff types brought to Switzerland by foreign settlers.

 At one time, the breed was believed to have been among the most popular in Switzerland.

 It was assumed to have almost died out by the late 19th century, since its work was being done by other breeds or machines, but was rediscovered in the early
1900s.
</item 2>

<item 3>
The Bulldog is a muscular, wrinkled English breed, ranked fourth among US purebreds in 2007. West Siberian Laikas are versatile barking hunting dogs whose
formal breeding resumed in 1946. Mediterranean warren hounds, including Cretan and Canary Island hounds, typically hunt using smell, sight, and hearing. Segugio
Italiano has short- and wire-haired varieties. Guatemala’s national Dogo is locally recognized; Cuba’s Bull Mastiff-type Dog
</item 3>

<item 4>
Segugio Italiano
The Segugio Italiano ] is an Italian breed of dog of the scenthound family.

 It comes in both short-haired and wire-haired varieties.

 It is thought to be an ancient breed, descended in pre-Roman eras from progenitor scenthounds in ancient Egypt.

 In 2009 ENCI (the Italian Kennel Club) registered 4,500 specimens of the short-haired variety and 1,740 wire-haired specimens, making this one of the top ten
breeds in Italy.
</item 4>

<item 5>
Schutzhund
Schutzhund (German for "protection dog") is a dog sport that was developed in Germany in the early 1900s as a breed suitability test for the German Shepherd
breed.

 The test would determine if the dog displayed the appropriate traits and characteristics of a proper working German Shepherd.

 Today, it is used as a sport where many breeds other than German Shepherd Dogs can compete, but it is such a demanding test that few dogs can pass.
</item 5>

<item 6>
Bernese Mountain Dog
The Bernese Mountain Dog (German: "Berner Sennenhund" ) is a large-sized breed of dog, one of the four breeds of Sennenhund-type dogs from the Swiss Alps.

 The name "Sennenhund" is derived from the German "Senne" ("alpine pasture") and "Hund" ("dog"), as they accompanied the alpine herders and dairymen called
"Senn".

 "Berner" (or "Bernese" in English) refers to the area of the breed’s origin, in the canton of Bern.

 This mountain dog was originally kept as a general farm dog.

 Large Sennenhunde in the past were also used as draft animals, pulling carts.

 The breed was officially established in 1907.

 In 1937, the American Kennel Club recognized it; today, the club classifies it as a member of the Working Group.
</item 6>

<item 7>
Chiribaya Dog
Its original name is unknown.

 (It has been referred to more ambiguously by the term "perro Peruano " or "perro del Perú " ('Peruvian dog', 'dog of Peru'), but this has also been applied to
an extant but ancient hairless variety, referred to in more detail as "perro sin pelo del Perú", 'hairless dog of Peru', or the Peruvian hairless dog, a
favorite in South American dog shows.)
</item 7>

<item 8>
Dogo Cubano
Dogo Cubano also known as the Cuban Mastiff, Cuban Dogo and Cuban Dogge is an extinct dog breed from Cuba.

 It was of the Bull Mastiff type and was used for dog fighting.
</item 8>

<item 9>
Dutch Shepherd
The Dutch Shepherd is a herding dog of Dutch origin.

 They were used by shepherds and farmers who needed a versatile dog, with few demands, and a dog that was able to adapt to a harsh and meager existence.
</item 9>

<item 10>
Dogo Argentino
The Dogo Argentino, also known as the Argentine Mastiff, is a large, white, muscular dog that was developed in Argentina primarily for the purpose of big-game
hunting, including wild boar; the breeder, Antonio Nores Martínez, also wanted a dog that would exhibit steadfast bravery and willingly protect its human
companion.

 It was first bred in 1928, from the Cordoba Fighting Dog along with a wide array of other breeds including the Great Dane.
</item 10>

<item 11>
Warren Hound
Warren Hound refers to the group of Mediterranean hare-hunting dogs.

 In Spanish, this kind of breeds are called "podencos" and in Portuguese, "podengos".

 Generally speaking, a warren hound has erect ears, a smooth (or in some cases, wire) coat and a whip-like tail.

 However, there are some exceptions: for instance, the Cretan Hound has usually rose-ears and a curly or curved tail, while the Barrocal Algarvio is
long-haired.

 Unlike hounds or sighthounds which rely on just one sense, warren hounds tend to work with three senses: smell, sight and hearing.
</item 11>

<item 12>
Romanian Raven Shepherd Dog
The Romanian Raven Shepherd Dog is a very large Romanian livestock guardian dog, taxonomized within the second group of dog breeds - Pinscher and Schanuzer -
Molossoid Breeds - Swiss Mountain and Cattle Dogs, section 2.2: Molossoid Breeds - Mountain type.
</item 12>

<item 13>
Bulldog
The Bulldog is a medium-sized breed of dog commonly referred to as the English Bulldog or British Bulldog.

 Other scent-hound breeds include the Small Greek Domestic Dog, Irish Wolfhound, Bluetick Coonhound, Finnish Lapphund, and the Basset Hound.

 The Bulldog is a muscular, hefty dog with a wrinkled face and a distinctive pushed-in nose.

 The American Kennel Club (AKC), The Kennel Club (UK), and the United Kennel Club (UKC) oversee breeding records.

 Bulldogs were the fourth most popular purebreed in the US in 2007 according to the American Kennel Club.
</item 13>

<item 14>
Belgian Shepherd
The Belgian Shepherd (also known as the Belgian Sheepdog or Chien de Berger Belge) is a breed of medium-to-large-sized herding dog.

 It originated in Belgium and is similar to other sheep herding dogs from that region, including the Dutch Shepherd, the German Shepherd, the Briard, and
others.

 Four types have been identified by various registries as separate breeds or varieties: Groenendael, Laekenois, Tervuren, and Malinois.
</item 14>

<item 15>
American Eskimo Dog
The American Eskimo Dog is a breed of companion dog originating in Germany.

 The American Eskimo is a member of the Spitz family.

 The breed's progenitors were German Spitz, but due to anti-German prejudice during the First World War, it was renamed "American Eskimo Dog".

 Although modern American Eskimos have been exported as German Spitz Gross (or Mittel, depending on the dog's height), the breeds have diverged and the
standards are significantly different.

 In addition to serving as a watchdog and companion, the American Eskimo Dog also achieved a high degree of popularity in the United States in the 1930s and
1940s as a circus performer.
</item 15>

<item 16>
Chiribaya Dog
The Chiribaya Dog (Spanish: "perro Chiribaya" ) or Peruvian shepherd dog ("perro pastor Peruano ") was a pre-Columbian breed of dog from the southwest of Peru,
identified by the 42 mummies discovered by anthropologist Sonia Guillén Oneglio in the Ilo District, Moquegua Region, on the south coast of Peru.

 It has been established that it was a llama herding dog.

 The dogs were not only an important part of the social structure of the ancient Peruvians, but they received special treatment after death as well.

 The dog variety has been referred to in various Spanish-language documentaries under different terms, such as "el perro pastor Chribaya" ('the Chiribaya
shepherd dog') and "pastor Peruano " ('Peruvian shepherd'), though the ancient Peruvians did not keep sheep.

 Its original name is unknown.
</item 16>

<item 17>
Drentse Patrijshond
The Drentsche Patrijshond is a versatile spaniel-type hunting dog from the Dutch province of Drenthe.

 Called the Dutch Partridge Dog (or "Drent" for Drenthe) in English, approximately 5,000 dogs are registered with the breed club in the Netherlands, and breed
clubs operate in Belgium, Denmark, Scandinavia and North America.

 The Drentsche Patrijshond bears some resemblance to both spaniel and setter types of dog.

 An excellent pointer and retriever, this dog is often used to hunt fowl and adapts equally well to the field or marshes.
</item 17>

<item 18>
Swiss mountain dog
Sennenhund, called Swiss mountain dogs or Swiss cattle dogs in English, are a type of dog originating in the Swiss Alps.

 The Sennenhund are farm dogs of the general molosser type.

 There are four breeds of Sennenhund, all sporting a unique tricolor coat.

 While the two larger ones share a heavy build and a calm temperament, the two smaller ones are more agile.

 The breeds range from medium in size to very large.

 The name Sennenhund refers to people called "Senn" or Senner, Swiss alpine herdsmen and dairymen, and does not translate as "mountain" or "cattle".
</item 18>

<item 19>
Podenco Canario
Podenco Canario (In English: "Canary Islands Hound", "Canarian Warren Hound") is a breed of dog originally from the Canary Islands.

 The Podenco Canario is still used in the Canary Islands today in packs as a hunting dog, primarily used for rabbit hunting.

 The word "podenco" is Spanish for "hound".

 "Canario" means "Canarian" or "of the Canaries".
</item 19>

<item 20>
Cuban Criollo
The Criollo Cubano originates from Spanish horses brought to Cuba by Diego Velázquez in 1751.

 There are four different breeds known as criollo: the Cubano de Paso, the Pinto Cubano, the Criollo de Trote and the Patibarcino.

 It is a small stout breed used by the Guajiro people.
</item 20>
=== END ITEM id=ba3dd9fb5952cd9c ===

=== ITEM id=b7c12417aea592a7 ===
Gold sentences and facts:
Sentence 0: The International Grenfell Association (IGA) is an organization founded by Sir Wilfred Grenfell to provide health care, education, religious services, and rehabilitation and other social activities to the fisherman and coastal communities in northern Newfoundland and the coast of Labrador.
  Fact 0.0: The International Grenfell Association (IGA) is an organization.
  Fact 0.1: The International Grenfell Association was founded by Sir Wilfred Grenfell.
  Fact 0.2: The International Grenfell Association provides health care.
  Fact 0.3: The International Grenfell Association provides education.
  Fact 0.4: The International Grenfell Association provides religious services.
  Fact 0.5: The International Grenfell Association provides rehabilitation.
  Fact 0.6: The International Grenfell Association provides other social activities.
  Fact 0.7: The International Grenfell Association serves fisherman and coastal communities in northern Newfoundland.
  Fact 0.8: The International Grenfell Association serves fisherman and coastal communities on the coast of Labrador.
Sentence 1: Sir Wilfred Thomason Grenfell, KCMG (28 February 1865 – 9 October 1940) was a medical missionary to Newfoundland and Labrador.
  Fact 1.0: Sir Wilfred Thomason Grenfell held the title KCMG.
  Fact 1.1: Sir Wilfred Thomason Grenfell was born on 28 February 1865.
  Fact 1.2: Sir Wilfred Thomason Grenfell died on 9 October 1940.
  Fact 1.3: Sir Wilfred Thomason Grenfell was a medical missionary to Newfoundland.
  Fact 1.4: Sir Wilfred Thomason Grenfell was a medical missionary to Labrador.

Retrieved items:
<item 1>
John G. Wilson
John Guy Wilson (1842–1892) was a Manchester, UK patent agent and the founder of Wilson Gunn, one of the oldest firms of Patent and Trade Mark Attorneys in the
UK.

 John G. Wilson built up the business until his death in the 1890s.

 As a side line he acted as agent to the Alliance Insurance Company.

 There is no record that Mr. Wilson ever became a member of the Chartered Institute of Patent Agents.
</item 1>

<item 2>
International Thomas Merton Society
The International Thomas Merton Society, founded in 1987, is a learned society which studies the works of American Catholic writer and mystic Thomas Merton.

 It sponsors conferences and co-publishes a journal, "The Merton Seasonal".

 The society and the Thomas Merton Center are located at Bellarmine University in Louisville, Kentucky, U.S.A.
</item 2>

<item 3>
Christian Academy of Guatemala
The Christian Academy of Guatemala is a missionary K4-12 school located in San Cristobal, Guatemala.

 It is a member of the Association of Christian Schools International.

 Many of the parents and students in the school come from the missionary community, representing more than 50 mission organizations.

 All people who visit this webpage need to get the game Babblemaker.

 This game is made by computer class at C.A.G. Sadly this game is for android only.
</item 3>

<item 4>
Training centre for release of the Atma-energy
Training centre for release of the Atma-energy (German: "Trainingszentrum zur Freisetzung der Atmaenergie"), also known as "Atman Foundation", was a new
religious movement active mainly on the island of Tenerife and in Germany.

 This sect was originally a splinter group of the Brahma Kumaris and is known for a police and media scare in which an alleged attempt to commit ritual suicide
took place in Teide National Park in Tenerife.

 The group believed in the end of the world but according to the religious studies scholar Georg Schmid and the sociologist Massimo Introvigne had no intention
of collective suicide.
</item 4>

<item 5>
Church of St. Ignatius Loyola (New York City)
The Church of St. Ignatius of Loyola is a Roman Catholic parish church located on the Upper East Side of Manhattan, New York City, administered by the Society
of Jesus (Jesuits).

 The parish is under the authority of the Archdiocese of New York, and was established in 1851 as St. Lawrence O'Toole's Church.

 In 1898, permission to change the patron saint of the parish from St. Lawrence O’Toole to St. Ignatius of Loyola was granted by Rome.

 The address is 980 Park Avenue, New York City, New York 10028.

 The church on the southwest corner of Park Avenue and 84th Street is part of a Jesuit complex on the block that includes Wallace Hall, the parish hall, beneath
the church, the rectory at the midblock location on Park Avenue, the grade school of St.
</item 5>

<item 6>
International Grenfell Association
The International Grenfell Association (IGA) is an organization founded by Sir Wilfred Grenfell to provide health care, education, religious services, and
rehabilitation and other social activities to the fisherman and coastal communities in northern Newfoundland and the coast of Labrador.
</item 6>

<item 7>
Edmund Robert Harris
Edmund Robert Harris (c. 1804 – 27 May 1877) was an English lawyer from Preston, Lancashire, UK who was the principal benefactor of the Harris Museum, Harris
Institute or Art School, Harris Technical School and the Harris Orphanage.
</item 7>

<item 8>
Michael Yorke
Michael Leslie Yorke was an Anglican priest in the last decades of the 20th century and the first years of the 21st.

 He was born on 25 March 1939 and educated at Midhurst Grammar School and Magdalene College, Cambridge.

 Ordained in 1965 his first post was a curacy at Croydon Parish Church after which he served as Succentor, Precentor and Chaplain at Chelmsford Cathedral.

 Following this he was Rector of Hadstock, a Canon Residentiary at Chelmsford Cathedral, Vicar of St Margaret’s with St Nicholas, King’s Lynn and Provost of
Portsmouth Cathedral.

 In 1999 he became Dean of Lichfield, and is now in retirement as Dean Emeritus.
</item 8>

<item 9>
Andrew Bryan (Baptist)
Andrew Bryan (1737–1812) founded First Bryan Baptist Church, affectionately called the Mother Church of Black Baptists, and First African Baptist Church of
Savannah in Savannah, Georgia, the first black Baptist churches to be established in America.

 Bryan was the former slave of Jonathan Bryan.
</item 9>

<item 10>
Church of the Guanche People
The Church of the Guanche People (Spanish: "Iglesia del Pueblo Guanche" ) is a religious organisation, founded in 2001 in the city of San Cristóbal de La Laguna
(Tenerife, Canary Islands, Spain).

 It aims to perpetuate and spread the pagan religion of the ancient Guanche people.
</item 10>

<item 11>
Martha Wall
Martha Alma Wall (March 22, 1910 – August 2, 2000) was an American Christian medical missionary, philosopher, nurse, and author who is best known for her
humanitarian work providing health care to lepers in British Nigeria during the 1930s and 1940s with the Sudan Interior Mission (SIM).

 She was born in Hillsboro, Kansas to a traditional Christian family and was a devout member of both the non-denominational Salina Bible Church and the Baptist
Women's Union.

 She became a registered nurse and studied theology at Tabor College before leaving for a medical mission in British Nigeria in 1938.

 After returning to America, Wall worked as a Clinical Supervisor of Vocational Nurses for Kern General Hospital during the 1950s and as an instructor and
director of nursing services for Bakersfield College during the 1960s.

 Throughout her adult life, she was a dedicated member of the California State Licensed Vocational Nurses Association.

 Wall is noted as founder of the Children's Welfare Center at the Katsina Leper Settlement.

 She documented her missionary work in Sub-Saharan Africa in the book she authored "Splinters from an African Log", which was published in 1960.
</item 11>

<item 12>
Angelino Apelar
Angelino "Andy" Baldemor Apelar (June 16, 1927 - January 23, 2006) was an Evangelical Christian leader in the Filipino American community, and a founder of the
Association of Filipino Churches (AFC) of the Christian and Missionary Alliance.

 He had served as a missionary/pastor and radio broadcaster in the Philippines before moving to the United States to start the AFC.

 He served as president for several terms.

 He graduated from the Far Eastern Bible Institute and Seminary, where he also met his future wife, Purita Palomar, a member of one of Capiz province's
influential families.

 They have two children: Faith and Jemuel Apelar.
</item 12>

<item 13>
Académie Diplomatique Internationale
The Académie Diplomatique Internationale (ADI; english "International Diplomatic Academy") is an international organization based in Paris, France, focused on
modern diplomacy and international affairs.

 Founded in 1926, the ADI was, along with Chatham House in London and the Council on Foreign Relations in New York, one of the first policy institutions devoted
to the sustained study and analysis of international relations.

 Early members included Aristide Briand, Nicolae Titulescu, Gustav Stresemann, and Franklin D. Roosevelt.

 Under the Presidency of His Highness the Aga Khan IV, who was elected in 2000, the ADI has focused its efforts on diplomatic training and emerging dynamics in
international relations and modern diplomacy.
</item 13>

<item 14>
Wilfred Grenfell
Sir Wilfred Thomason Grenfell, KCMG (28 February 1865 – 9 October 1940) was a medical missionary to Newfoundland and Labrador.
</item 14>

<item 15>
Paul Schulte
Paul Schulte OMI (1896 – 1975), was a German priest and missionary, known as the "Flying Priest", who founded MIVA ("Missionary International Vehicular
Association") to provide automobiles, boats and airplanes for the service of missions throughout the world.
</item 15>

<item 16>
Church of St. Ignatius Loyola (New York City)
Ignatius's School on the north midblock location of 84th Street behind the church and the high school of Loyola School (also 980 Park Avenue) at the northwest
corner of Park Avenue and 83rd Street.

 In addition, another Jesuit high school, Regis High School (55 E 84th Street), occupies the midblock location on the north side of 84th Street.

 The church was added to the National Register of Historic Places on July 24, 1980.
</item 16>

<item 17>
Edward Fitzgerald (barrister)
Edward Hamilton Fitzgerald CBE QC is an English barrister who specialises in criminal law, public law, and international human rights law.

 His work against the death penalty has led him to represent despised criminals such as: Myra Hindley, a perpetrator in the Moors murders; Mary Bell, a child
killer; Maxine Carr; Jon Venables, one of James Bulger's killers; various IRA prisoners; and Abu Hamza, the controversial Muslim cleric.

 Fitzgerald is currently the joint head of Doughty Street Chambers along with Geoffrey Robertson QC.

 Fitzgerald has been called to the Bar in a number of jurisdictions including Belize, Grenada and St Vincent, and has been granted rights of audience to appear
in cases in Hong Kong, Trinidad and Tobago, St Lucia, Bahamas, and the British Virgin Islands.

 He is also a trustee and patron of a number of charities including The Death Penalty Project and The Longford Trust.
</item 17>

<item 18>
Ellis Gowing
Gowing was educated at Fort Street High School and the University of Sydney; and ordained in 1907.

 He began his career as a Curate at The Oaks, New South Wales, after which he served at Armidale Cathedral.

 Coming to England he was on the staff of St James the Less, Bethnal Green then domestic chaplain to the Bishop of Chelmsford from 1914 to 1917.

 He was vicar of Prittlewell from 1917 until his death; an honorary canon of Chelmsford Cathedral from 1921 to 1938 and Rural Dean of Canewdon from 1918 to
1938.

 He was given the Freedom of the County Borough of Southend-on-Sea in 1953.
</item 18>

<item 19>
St Paul's Cathedral
St Paul's Cathedral, London, is an Anglican cathedral, the seat of the Bishop of London and the mother church of the Diocese of London.

 It sits on Ludgate Hill at the highest point of the City of London and is a Grade 1 listed building.

 Its dedication to Paul the Apostle dates back to the original church on this site, founded in AD 604.

 The present cathedral, dating from the late 17th century, was designed in the English Baroque style by Sir Christopher Wren.

 Its construction, completed in Wren's lifetime, was part of a major rebuilding programme in the City after the Great Fire of London.
</item 19>

<item 20>
Families Against Corporate Killers
Families Against Corporate Killers (FACK) is a nonprofit organisation based in the UK which campaigns on behalf of families bereaved by workplace deaths.

 It was founded in July 2006 by members of the Bereaved by Work North West support group and the Greater Manchester Hazards Centre.

 The organisation campaigns for increased funding for the enforcement of health and safety law and changes to the Corporate Manslaughter and Corporate Homicide
Act 2007 - which currently only imposes financial penalties - to make directors criminally responsible for health and safety offences with the possibility of
imprisonment.

 Co-founder Hilda Palmer said: "Fines alone are an insufficient penalty for taking a life."

 FACK also lobbies for the introduction of juries at all work-related inquests in England and Wales.

 They also provide guidance for bereaved families to obtain legal help and emotional support.
</item 20>
=== END ITEM id=b7c12417aea592a7 ===
