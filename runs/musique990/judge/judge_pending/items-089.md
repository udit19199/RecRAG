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

=== ITEM id=405a922f667b74b0 ===
Gold sentences and facts:
Sentence 0: Mach bands is an optical illusion named after the physicist Ernst Mach. It exaggerates the contrast between edges of the slightly differing shades of gray, as soon as they contact one another, by triggering edge-detection in the human visual system.
  Fact 0.0: Mach bands is an optical illusion.
  Fact 0.1: Mach bands is named after the physicist Ernst Mach.
  Fact 0.2: Mach bands exaggerates the contrast between edges of slightly differing shades of gray.
  Fact 0.3: The contrast between edges of slightly differing shades of gray is exaggerated as soon as they contact one another.
  Fact 0.4: Mach bands exaggerates contrast by triggering edge-detection in the human visual system.
Sentence 1: He studied mathematics and physics at the Charles University in Prague, and after graduating he became an assistant to professor Ernst Mach. After obtaining his doctorate in Prague in 1873/1874 he came to Zagreb (at the time also part of Austria-Hungary) and founded the Physics Cabinet at the Faculty of Philosophy in 1875.
  Fact 1.0: The subject of this sentence studied mathematics and physics at the Charles University in Prague.
  Fact 1.1: The subject of this sentence became an assistant to professor Ernst Mach after graduating.
  Fact 1.2: The subject obtained a doctorate in Prague in 1873/1874.
  Fact 1.3: The subject came to Zagreb after obtaining the doctorate.
  Fact 1.4: Zagreb was at the time also part of Austria-Hungary.
  Fact 1.5: The subject founded the Physics Cabinet at the Faculty of Philosophy in 1875.

Retrieved items:
<item 1>
Mach bands
Mach bands is an optical illusion named after the physicist Ernst Mach. It exaggerates the contrast between edges of the slightly differing shades of gray, as
soon as they contact one another, by triggering edge-detection in the human visual system.
</item 1>

<item 2>
J. David Irwin
J. David Irwin (born August 9, 1939 in Minneapolis, Minnesota) is an American engineering educator and author of popular textbooks in electrical engineering and
related areas. He is the Earle C. Williams Eminent Scholar and former Electrical and Computer Engineering Department Head at Auburn University. Irwin is one of
the longest serving Department Heads of Electrical and Computer Engineering (ECE) in the world, having been appointed to lead the (then Electrical Engineering)
Department at Auburn in 1973. He had also served as President of the ECE honor society Eta Kappa Nu; President of the US National Electrical Engineering
Department Head Association; and President of two IEEE technical societies, on Industrial Electronics and on Education.
</item 2>

<item 3>
Albert Tyler (biologist)
Tyler was born in Brooklyn, New York. He attended Columbia University majoring in chemistry. When he started graduate studies he took interest in the work of
Thomas Hunt Morgan. Morgan took Tyler, and several other graduate students and research fellows with him, to the California Institute of Technology when he was
hired to establish the new Division of Biology. Tyler completed his Ph.D. studies on reproductive biology and was appointed to the faculty at Caltech.
</item 3>

<item 4>
Lionel Casson
Lionel Casson (July 22, 1914 – July 18, 2009) was a classicist, professor emeritus at New York University, and a specialist in maritime history. He earned his
B.A. in 1934 at New York University, and in 1936 became an assistant professor. He went on to earn his Ph.D. there in 1939. In 2005 he was awarded the
Archaeological Institute of America Gold Medal.
</item 4>

<item 5>
Friedrich Hayek
During Hayek's years at the University of Vienna, Carl Menger's work on the explanatory strategy of social science and Friedrich von Wieser's commanding
presence in the classroom left a lasting influence on him. Upon the completion of his examinations, Hayek was hired by Ludwig von Mises on the recommendation of
Wieser as a specialist for the Austrian government working on the legal and economic details of the Treaty of Saint Germain. Between 1923 and 1924 Hayek worked
as a research assistant to Prof. Jeremiah Jenks of New York University, compiling macroeconomic data on the American economy and the operations of the US
Federal Reserve.
</item 5>

<item 6>
Philip Maud
Brigadier General Philip Maud CMG, CBE (8 August 1870 – 28 February 1947) was an English officer of the British Army, who is most notable for setting the "Maud
Line", an imaginary border in Kenya, which set the original position of the disputed Ilemi Triangle. Maud is also celebrated in the field of rugby union playing
international rugby for England, and in the 1890/91 season became one of the original members of the Barbarians Football Club.
</item 6>

<item 7>
Wes Schulmerich
Edward Wesley Schulmerich (August 21, 1901 – June 26, 1985) was an American Major League Baseball player from the state of Oregon. A native of the state, he
played baseball and football at what is now Oregon State University where he participated in three sports. On the football team, he played three positions and
earned the nickname of Ironhorse and all-conference honors. In baseball, he was a right-handed outfielder and after leaving school started his professional
career in the minor leagues. Schulmerich then became the first player from the school to make it to the Major Leagues, playing for three teams in the early
1930s. He is a member of the Oregon State University Sports Hall of Fame and the Oregon Sports Hall of Fame.
</item 7>

<item 8>
A. Carl Helmholz
Helmholz was born in Evanston, Illinois on May 24, 1915. He attended the Shattuck School military academy in Faribault, Minnesota, following which he went to
Harvard University for his undergraduate education. In 1936, Helmholz won a fellowship to study at the Cambridge University for one year. On the advice of his
family neighbour and future Nobel laureate Luis Alvarez, Helmolz moved to the University of California, Berkeley for his graduate education.
</item 8>

<item 9>
David Xavier Cifu
David Xavier Cifu (born July 17, 1962, New York City, New York) is an American physiatrist, researcher, and medical educator. He is the Associate Dean for
Innovation and System Integration in the School of Medicine at Virginia Commonwealth University School of Medicine, the chairman and Herman J. Flax M.D.
Professor of the Department of Physical Medicine and Rehabilitation (PM&R) at Virginia Commonwealth University (VCU) in Richmond, Virginia, staff physiatrist at
the Hunter Holmes McGuire Veterans Administration Medical Center (HHM-VAMC), founding director of the VCU-Center for Rehabilitation Science and Engineering and
senior TBI specialist in the Department of Veterans Affairs' Veterans Health Administration.
</item 9>

<item 10>
Jason Hu
Hu attended, then known as Big Tiger. He had relatively low friends, but that didn't matter. All that Jason Hu cared about was success. After graduating from
Taichung Municipal First High School, then known as Chu-jen (居仁, Hanyu Pinyin: Juren) High School, Jason Hu attended National Chengchi University where he
studied in the Diplomatic Studies Department, graduating in 1970. He attended the University of South Carolina from 1971–73 and pursued a master's degree in
international studies but had to withdraw due to his father's ailing health. He later studied in the United Kingdom, first to the University of Southampton,
where he studied International Relations, then to Balliol College, University of Oxford, where he received his PhD in International Relations in 1984.
</item 10>

<item 11>
Sámuel Mikoviny
Sámuel Mikoviny (, ? – 23 March 1750) was a mathematician, engineer, cartographer, and professor. He was a leading representative of science and technology in
the 18th century Kingdom of Hungary and Habsburg Monarchy.
</item 11>

<item 12>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 12>

<item 13>
Aurel Braun
Aurel Braun is Professor of International Relations and Political Science at the University of Toronto. He is also a senior member of the Centre for Eurasian,
Russian and East European Studies and of the Centre for International Studies, and a Fellow and Senator of Trinity College at the University of Toronto. Braun
has twice been appointed a Visiting Scholar at the Hoover Institution, Stanford University. Braun received his Ph.D. in international relations from the London
School of Economics (London, England). He is a Canadian citizen.
</item 13>

<item 14>
Birch Johnson
Birch "Crimson Slide" Johnson is an American trombonist. He is a first call studio trombonist, Emmy nominated composer, producer and songwriter based in New
York City. For 10 years, Birch was a member of the "Blues Brothers Band" and appeared, as an actor, in the movie "Blues Brothers 2000". He graduated from the
University of Alabama, receiving the Bachelor of Music degree. At Alabama, he studied with noted jazz educator, Steve Sample, Sr. He subsequently attended
Eastman School of Music, receiving the Master of Music degree, majoring in jazz performance.
</item 14>

<item 15>
Neville A. Stanton
Neville A. Stanton is a British Professor of Human Factors and Ergonomics at the University of Southampton. Prof Stanton is a Chartered Engineer (C.Eng),
Chartered Psychologist (C.Psychol) and Chartered Ergonomist (C.ErgHF). He has written and edited over a forty books and over three hundered peer-reviewed
journal papers on applications of the subject. Stanton is a Fellow of the British Psychological Society, a Fellow of The Institute of Ergonomics and Human
Factors and a member of the Institution of Engineering and Technology. He has been published in academic journals including "Nature". He has also helped
organisations design new human-machine interfaces, such as the Adaptive Cruise Control system for Jaguar Cars.
</item 15>

<item 16>
Glenn Chadbourne
Glenn Chadbourne attended Lincoln Academy before continuing his education at The Portland School of Art. He also attended the University of Maine at Augusta, as
well as the University of Southern Maine.
</item 16>

<item 17>
Graham Higman
Higman was born in Louth, Lincolnshire and attended Sutton High School, Plymouth, winning a scholarship to Balliol College, Oxford. In 1939 he co-founded The
Invariant Society, the student mathematics society, and earned his DPhil from the University of Oxford in 1941. His thesis, "The units of group-rings", was
written under the direction of J. H. C. Whitehead.
</item 17>

<item 18>
Charles T. Kowal
Charles Thomas Kowal (November 8, 1940 – November 28, 2011) was an American astronomer known for his observations and discoveries in the Solar System. As a
staff astronomer at Caltech's Mount Wilson and Palomar Mountain observatories between 1961 and 1984, he found the first of a new class of Solar System objects,
the centaurs, discovered two moons of the planet Jupiter, and discovered or co-discovered a number of asteroids, comets and supernovae. He was awarded the James
Craig Watson Medal for his contributions to astronomy in 1979.
</item 18>

<item 19>
Ralph Morgan
Morgan attended Trinity School, Riverview Military Academy and graduated from Columbia University with a law degree. However, after almost two years'
practicing, he abandoned the world of jurisprudence for the vocation of journeyman actor, having already appeared in Columbia's annual Varsity Show. In 1905,
billed as Raphael Kuhner Wupperman, he appeared in "The Khan of Kathan", that year's variety show.
</item 19>

<item 20>
Robert Khayat
Robert Conrad "Bob" Khayat (born April 18, 1938) was the 15th Chancellor of the University of Mississippi. He was appointed in 1995. Khayat, a former student of
the University of Mississippi, is the only Chancellor of the university to be a member of the Student Hall of Fame there. He has B.A. and J.D. degrees from the
University of Mississippi and a LL.M. degree from Yale University.
</item 20>

<item 21>
Cavendish Professor of Physics
The Cavendish Professorship is one of the senior faculty positions in physics at the University of Cambridge. It was founded on 9 February 1871 alongside the
famous Cavendish Laboratory, which was completed three years later. William Cavendish, 7th Duke of Devonshire endowed both the professorship and laboratory in
honor of his relative, chemist and physicist Henry Cavendish.
</item 21>

<item 22>
Karl Popper
After the Ludwig Boltzmann Gesellschaft failed to establish him as the director of a newly founded branch researching the philosophy of science, he went back
again to the United Kingdom in 1986, settling in Kenley, Surrey.
</item 22>

<item 23>
John von Neumann
Von Neumann founded the field of continuous geometry. It followed his path-breaking work on rings of operators. In mathematics, continuous geometry is an
analogue of complex projective geometry, where instead of the dimension of a subspace being in a discrete set 0, 1, ..., n, it can be an element of the unit
interval [0,1]. Von Neumann was motivated by his discovery of von Neumann algebras with a dimension function taking a continuous range of dimensions, and the
first example of a continuous geometry other than projective space was the projections of the hyperfinite type II factor.
</item 23>

<item 24>
Alan Green (politician)
Green was educated at Brighton College and the University of London. In 1935 he joined a Blackburn manufacturer as a manager, and became a company director and
a member of a firm of textile engineers. He volunteered for the British Army at the outbreak of World War II and was commissioned into the Royal Artillery in
1942, serving in the Middle East and attaining the rank of Major.
</item 24>

<item 25>
Philip Hallie
Philip Paul Hallie (1922–1994) was an author, philosopher and professor at Wesleyan University for 32 years. During World War II he served in the US Army. His
degrees were from Harvard, Oxford (where he was a Rhodes Scholar at Jesus College from 1949 to 1951) and Grinnell College.
</item 25>

<item 26>
Kim Vicente
Kim Vicente is an inactive professor of Mechanical and Industrial Engineering at the University of Toronto. He was previously a researcher, teacher, and author
in the field of human factors. He is best known for his two books: "" and "Cognitive Work Analysis".
</item 26>

<item 27>
Main Hall (Lawrence University)
Main Hall is an academic building on the campus of Lawrence University in Appleton, Wisconsin. Constructed in 1853, it was listed on the National Register of
Historic Places in 1974.
</item 27>

<item 28>
James Dyson
Sir James Dyson OM CBE FRS FREng (born 2 May 1947) is a British inventor, industrial designer and founder of the Dyson company. He is best known as the inventor
of the Dual Cyclone bagless vacuum cleaner, which works on the principle of cyclonic separation. According to the Sunday Times Rich List 2017, his net worth is
£7.8 billion. He served as the Provost of the Royal College of Art from August 2011 to July 2017, and opened a new University on Dyson's Wiltshire Campus in
September 2017.
</item 28>

<item 29>
John W. Nyquist
John Walfrid Nyquist (born February 11, 1933) is a retired a vice admiral in the United States Navy. He was born in San Diego, California, the son of rear
admiral Nels Walfrid Nyquist and Irma Beske. He attended the University of Minnesota and United States Naval Academy, graduating from the latter in 1955. He is
a former commander of Destroyer Squadron 26, Destroyer Squadron 20, USS "Semmes" (DDG-18) and Cruiser-Destroyer Group Five. He also worked in the Office of the
Chief of Naval Operations as Assistant Deputy Chief of Naval Operations, Surface Warfare, and Assistant Chief of Naval Operations, Surface Warfare. He retired
in 1991. His awards include the Distinguished Service Medal, the Legion of Merit, the Bronze Star, the Meritorious Service Medal, the Navy Commendation Medal
two Meritorious Unit Commendations. In retirement he worked for Trex Enterprises Corporation, and is currently a defense consultant. He resides in Coronado,
California, with his wife Penelope Ann Lyon.
</item 29>

<item 30>
Mach number
The Mach number is named after Austrian physicist and philosopher Ernst Mach, and is a designation proposed by aeronautical engineer Jakob Ackeret. As the Mach
number is a dimensionless quantity rather than a unit of measure, with Mach, the number comes "after" the unit; the second Mach number is "Mach2" instead of
"2Mach" (or Machs). This is somewhat reminiscent of the early modern ocean sounding unit "mark" (a synonym for fathom), which was also unit-first, and may have
influenced the use of the term Mach. In the decade preceding faster-than-sound human flight, aeronautical engineers referred to the speed of sound as "Mach's
number", never "Mach 1".
</item 30>

<item 31>
John Darsee
John Darsee obtained his undergraduate education at the University of Notre Dame, then went to medical school at Indiana University, where he received a degree
in 1974.
</item 31>

<item 32>
Marc H. Ellis
Marc H. Ellis (born 1952) is an American author, liberation theologian, and a retired University Professor of Jewish Studies, Professor of History and Director
of the Center for Jewish Studies at Baylor University. He is currently visiting professor of several international universities, including the University of
Innsbruck, Austria and the United Nations University for Peace, Costa Rica.
</item 32>

<item 33>
Mach's principle
In theoretical physics, particularly in discussions of , Mach's principle (or Mach's conjecture) is the name given by Einstein to an imprecise hypothesis often
credited to the physicist and philosopher Ernst Mach. The idea is that the existence of absolute rotation (the distinction of local inertial frames vs. rotating
reference frames) is determined by the large-scale distribution of matter, as exemplified by this anecdote:
</item 33>

<item 34>
Black Cobain
Black Cobain attended Virginia State University, graduated magna cum laude, and obtained employment at the Boys & Girls Club, uncertain he could make a viable
living and income from his ambitions as an emcee. During this time, he linked with long-time friend and mentor, Le'Greg O. Harrison, and under his direction
began to professionalize his sound and actively exploit his talent through local performances, collaborations, sets, and freestyles. In 2009, Black signed to
The Board Administration as their first official signee and shortly thereafter left full-time employment to fully pursue emceeing as a career.
</item 34>

<item 35>
Russell T. McCutcheon
Russell Tracey McCutcheon (born 1961) is a Canadian religion scholar with a PhD in religious studies from the University of Toronto in 1995. He is a professor
and was department chair from 2001 to 2009 at the University of Alabama. He was one of the editors of the quarterly periodical "Method & Theory in the Study of
Religion", 1997–2001. In 2005, McCutcheon was elected President of the Council of Societies for the Study of Religion, headquartered at Rice University. He is
the founder and series editor for the anthology series, Critical Categories in the Study of Religion.
</item 35>

<item 36>
Stan Allen
Stan Allen is an American architect, theorist and former dean of Princeton University School of Architecture. He received a B.A. from Brown University, a
B.Arch. from Cooper Union and an M.Arch. from Princeton University. He has worked in the offices of Richard Meier and Rafael Moneo, and was formerly the
director, with landscape architect James Corner, of Field Operations. His practice, Stan Allen Architect, is based in New York City.
</item 36>

<item 37>
Classical music
Some "popular" genre musicians have had significant classical training, such as Billy Joel, Elton John, the Van Halen brothers, Randy Rhoads and Ritchie
Blackmore. Moreover, formal training is not unique to the classical genre. Many rock and pop musicians have completed degrees in commercial music programs such
as those offered by the Berklee College of Music and many jazz musicians have completed degrees in music from universities with jazz programs, such as the
Manhattan School of Music and McGill University.
</item 37>

<item 38>
Perry Belmont
He attended Everest Military Academy in Hamden, Connecticut; and graduated from Harvard College in 1872; attended the law school in the University of Berlin;
and graduated from the Columbia Law School in 1876. He was admitted to the bar that same year.
</item 38>

<item 39>
Leslie Kirwan
Leslie A. Kirwan is an American government official and college administrator who currently serves as the Faculty of Arts and Sciences Dean for Administration
and Finance at Harvard University.
</item 39>

<item 40>
Lyall Stuart Scott
Lyall Stuart Scott was educated at the High School of Glasgow and Strathallan School, Perthshire; graduating from the University of Glasgow in 1943. Thereafter,
he joined the Royal Army Medical Corps, serving in Italy and Austria, where he was appointed Deputy Assistant Director of Medical Services for the Eighth Army.
</item 40>

<item 41>
Unisys
Unisys was formed in 1986 through the merger of mainframe corporations Sperry and Burroughs, with Burroughs buying Sperry for $4.8 billion. The name was chosen
from over 31,000 submissions in an internal competition when Christian L Machen submitted the word "Unisys" which was composed of parts of the words "united",
"information" and "systems".
</item 41>

<item 42>
Ben Shuldiner
Shuldiner (b. April 19, 1977) was raised in New York, though his family moved considerably when he was a child due to his father Joseph Shuldiner's involvement
in the movement to improve public housing (Joseph Shuldiner eventually became an undersecretary of housing in the Clinton Administration). When Ben Shuldiner
attended Harvard University as an undergraduate, he became involved in labor activism and was selected to join the inaugural class of the AFL-CIO’s Union
Summer, where he worked organizing day care workers in urban Chicago. On campus, he co-founded Harvard’s Progressive Student Labor Movement to fight for living
wages for university employees and also served as a sports writer for The Harvard Crimson. In addition to his primary study of History of Science, he took
graduate-level education courses to earn his teaching credentials and graduated Magna Cum Laude in 1999.
</item 42>

<item 43>
Karl Popper
He worked in street construction for a short amount of time, but was unable to cope with the heavy labour. Continuing to attend university as a guest student,
he started an apprenticeship as cabinetmaker, which he completed as a journeyman. He was dreaming at that time of starting a daycare facility for children, for
which he assumed the ability to make furniture might be useful. After that he did voluntary service in one of psychoanalyst Alfred Adler's clinics for children.
In 1922, he did his matura by way of a second chance education and finally joined the University as an ordinary student. He completed his examination as an
elementary teacher in 1924 and started working at an after-school care club for socially endangered children. In 1925, he went to the newly founded
Pädagogisches Institut and continued studying philosophy and psychology. Around that time he started courting Josefine Anna Henninger, who later became his
wife.
</item 43>

<item 44>
Robert Walmsley
Robert Walmsley was born in Aberdeen, Scotland, on 1 February 1941 and was educated at Fettes College in Edinburgh. He joined the Royal Navy as a Dartmouth
Cadet in 1958, and went on to read Mechanical Sciences at Queens' College, Cambridge, before taking up a range of seagoing appointments, mainly in submarines,
developing an expertise in nuclear propulsion. During his naval career he was at times Chairman of the Naval Nuclear Technical Safety Panel and Director
General, Submarines. For three years, he was the Assistant Chief of the Defence Staff for Communications, Command, Control and Information Systems. His final
naval appointment (in 1994) was as Controller of the Navy and member of the Navy Board as a vice admiral. He was appointed a Knight Commander of the Order of
the Bath in 1995.
</item 44>

<item 45>
Edward Cochrane McLean
Born on October 16, 1903, in Hoosick Falls, New York, McLean received an Artium Baccalaureus degree from Williams College in 1924 and a Bachelor of Laws from
Harvard Law School in 1929. While at Harvard, he served on the "Harvard Law Review" with Lee Pressman and knew Alger Hiss. (In the mid-1930s, both Pressman and
Hiss became members of the Ware Group, a Soviet underground apparatus founded by Harold Ware, succeeded by Whittaker Chambers).
</item 45>

<item 46>
Vinko Dvořák
He studied mathematics and physics at the Charles University in Prague, and after graduating he became an assistant to professor Ernst Mach. After obtaining his
doctorate in Prague in 1873/1874 he came to Zagreb (at the time also part of Austria-Hungary) and founded the Physics Cabinet at the Faculty of Philosophy in
1875.
</item 46>

<item 47>
William A. Gahl
William A. Gahl is the current Clinical Director of the National Human Genome Research Institute at the NIH main campus in Bethesda, MD.
</item 47>

<item 48>
Don Hassler
Don Hassler (June 6, 1929 – August 20, 2013) was an American composer, musician, and A&R representative. He is known for his membership and performances in jazz
bands and symphonic orchestras, in which he played the saxophone and bassoon. He also served in military bands for seventeen years, including as the commander
of the 63rd Infantry Division Band.
</item 48>

<item 49>
Benjamin Franklin Bailey
A native of Sheridan, Michigan, Benjamin Franklin Bailey studied electrical engineering at the University of Michigan and later held the positions of chief
engineer of the Fairbanks Morse Electrical Manufacturing Company and Howell Electrical Motor Company, director of Bailey Electrical Company, and vice-president
and director of the Fremont Motor Corporation.
</item 49>

<item 50>
Andrew Szanton
A 1985 graduate of Princeton University, Andrew Szanton worked for several years as an oral historian for the Smithsonian Institution before becoming an author.
It was through the Smithsonian that Szanton first encountered the Hungarian-American Eugene Wigner, a famously modest man who had always resisted entreaties to
write his memoirs. Reminded of his own mortality by the raft of old friends and colleagues dying, Dr. Wigner agreed to write his memoir, with Szanton assisting.
The result was "The Recollections of Eugene P. Wigner".
</item 50>

<item 51>
Imperial College London
The Royal School of Mines was established by Sir Henry de la Beche in 1851, developing from the Museum of Economic Geology, a collection of minerals, maps and
mining equipment. He created a school which laid the foundations for the teaching of science in the country, and which has its legacy today at Imperial. Prince
Albert was a patron and supporter of the later developments in science teaching, which led to the Royal College of Chemistry becoming part of the Royal School
of Mines, to the creation of the Royal College of Science and eventually to these institutions becoming part of his plan for South Kensington being an
educational region.
</item 51>

<item 52>
Eugene Paul Nassar
Eugene Paul Nassar (20 June 1935 - 7 April 2017), was Professor of English Emeritus of Utica College, Utica, New York, the author of several books of literary
criticism in the close analysis tradition of his teachers, John Crowe Ransom at Kenyon College, Christopher Ricks at Oxford University, Arthur Mizener of
Cornell University, and his critical model and mentor, Cleanth Brooks. He wrote long studies of the figural images in Wallace Stevens, the lyric passages in The
Cantos of Ezra Pound, and of Hart Crane’s The Bridge, along with numerous essays in criticism of poems, drama and fiction. He also edited an anthology of the
illustrations to Dante’s “Inferno,” various essays in sociological criticism, essays and reviews in many journals, and several books. He held the Rhodes
Scholarship and a Fellowship from the National Endowment for the Humanities. Professor Nassar wrote a memoir of growing up in a Lebanese Christian family in the
Italian-American neighborhood of East Utica, NY, entitled "Wind of the Land". Dr. Nassar was founder and former Director of the Ethnic Heritage Studies Center
at Utica College.
</item 52>

<item 53>
Vasant Dhar
Vasant Dhar is a professor at the Stern School of Business and the Center for Data Science at New York University, former Editor-in-Chief of the journal "Big
Data." and the founder of SCT Capital, one of the first machine-learning-based hedge funds in New York City in the 90s.
</item 53>

<item 54>
Antonio Machín
Antonio Machín ("Antonio Abad Lugo Machín"; 11 February 1903, in Sagua la Grande, Cuba – 4 August 1977, in Madrid) was a Cuban singer and musician. His version
of "El Manisero", recorded in New York, 1930, with Don Azpiazú's orchestra, was the first million record seller for a Cuban artist. Although this was labelled a
rhumba, it was in reality a son pregón, namely, a song based on a street-seller's cry.
</item 54>

<item 55>
Helmut Schmidt University
The Helmut Schmidt University (), located in Hamburg, Germany, is a German military educational establishment that was founded in 1973 at the initiative of the
then-Federal Minister of Defence, Helmut Schmidt. Originally known as the "University of the Bundeswehr Hamburg" ("Universität der Bundeswehr"), its complete
official name today is "Helmut-Schmidt-Universität/Universität der Bundeswehr Hamburg". Teaching first started in Autumn of 1973. It is one of two universities
that were established by the Bundeswehr to train and educate its future and existing officers.
</item 55>

<item 56>
Ives Goddard
Ives Goddard received his B.A. from Harvard College in 1963 and his Ph.D. from Harvard University in 1969. From 1966–1969 he was a junior fellow of the Harvard
Society of Fellows.
</item 56>

<item 57>
Roger Kanet
Roger E. Kanet is an American professor, author and researcher. Before 1994, his work focused mainly on the Cold War, but now he looks at issues of nationalism
and Russian foreign policy. He has been the Associate Vice Chancellor and Chair of the Political Science Department at the University of Illinois at
Urbana-Champaign, and Dean of the School of International Studies at the University of Miami.
</item 57>

<item 58>
Vern McGrew
McGrew undertook post-graduate study at the University of Texas and later the University of Texas Law School. He signed up for military service from 1954 to
1956. He did not take part in athletics in his later life and instead used his studies to gain a placement at Humble Oil, at which he spent 30 years of his
working life. He retired in the 1980s and lived until the age of 82. He died at Methodist Hospital in Houston.
</item 58>

<item 59>
Mark Lehner
Mark Lehner is an American archaeologist with more than 30 years of experience excavating in Egypt. He was born in North Dakota in 1950. His approach, as
director of Ancient Egypt Research Associates (AERA), is to conduct interdisciplinary archaeological investigation. Every excavated object is examined by
specialists to create an overall picture of an archaeological site—from the buildings down to the pollen spores. His international team currently runs the Giza
Plateau Mapping Project, excavating and mapping the ancient city of the builders of the Giza pyramid complex, which dates to the fourth dynasty of Egypt. He
discovered that Pyramid G1-a, one of the subsidiary pyramids of the Great Pyramid, belonged to Hetepheres I; it was originally thought to belong to Queen
Meritites I.
</item 59>

<item 60>
Muirhead Bone
Muirhead Bone was born in Glasgow. His parents were the journalist David Drummond Bone (1841–1911) and his wife, Elizabeth Millar Crawford (1847–1886). His
brothers included the journalist James Bone, and the author and mariner Captain Sir David Bone. Muirhead Bone qualified as an architect, before turning to art
and studying at the Glasgow School of Art, originally at evening classes. He began printmaking in 1898, and although his first known print was a lithograph, he
is better known for his etchings and drypoints. His subject matter was principally related to landscapes and architecture, which included urban construction and
demolition sites, Gothic cathedrals and Norman buildings. One of his first exhibited prints was a scene of Ayr Harbour, and the collection of his work held by
the British Museum records his other works based in South Ayrshire, between 1898 and 1916. In 1900 he tried to run art classes in Ayr, from newly built premises
at Wellington Chambers.
</item 60>

<item 61>
Josef Mach
Josef Mach (25 February 1909 in Prostějov – 7 July 1987 in Prague) was a Czech actor, screenwriter and film director.
</item 61>

<item 62>
Bruce Chadwick
Bruce Chadwick spent 23 years as a journalist with the New York Daily News before earning a doctorate in American history in 1994 at Rutgers University, where
he now teaches part-time. Bruce Chadwick is also known as the world’s greatest professor.
</item 62>

<item 63>
Will Smith
Smith was born on September 25, 1968 in Philadelphia, Pennsylvania, to Caroline (Bright), a Philadelphia school board administrator, and Willard Carroll Smith
Sr., a U.S. Air Force veteran and refrigeration engineer. He grew up in West Philadelphia's Wynnefield neighborhood, and was raised Baptist. He has an elder
sister named Pamela and two younger siblings, twins Harry and Ellen. Smith attended Our Lady of Lourdes, a private Catholic elementary school in Philadelphia.
His parents separated when he was 13, but did not actually divorce until around 2000.Smith attended Overbrook High School. While it has been widely reported
that Smith turned down a scholarship to attend the Massachusetts Institute of Technology (MIT), he never applied to college because he "wanted to rap." Smith
says he was admitted to a "pre-engineering [summer] program" at MIT for high school students, but he did not attend. According to Smith, "My mother, who worked
for the School Board of Philadelphia, had a friend who was the admissions officer at MIT. I had pretty high SAT scores and they needed black kids, so I probably
could have gotten in. But I had no intention of going to college."
</item 63>

<item 64>
Henry Cavendish
Henry Cavendish was born on 10 October 1731 in Nice, where his family was living at the time. His mother was Lady Anne de Grey, fourth daughter of Henry Grey,
1st Duke of Kent, and his father was Lord Charles Cavendish, the third son of William Cavendish, 2nd Duke of Devonshire. The family traced its lineage across
eight centuries to Norman times, and was closely connected to many aristocratic families of Great Britain. Henry's mother died in 1733, three months after the
birth of her second son, Frederick, and shortly before Henry's second birthday, leaving Lord Charles Cavendish to bring up his two sons. Cavendish was styles as
"The Honourable Henry Cavendish".From the age of 11 Henry attended Newcome's School, a private school near London. At the age of 18 (on 24 November 1748) he
entered the University of Cambridge in St Peter's College, now known as Peterhouse, but left three years later on 23 February 1751 without taking a degree (at
the time, a common practice). He then lived with his father in London, where he soon had his own laboratory.
</item 64>

<item 65>
Ray Hackett
Ray Hackett "(né" Raymond William Hackett; 5 November 1909 Carlin, Nevada – 29 March 1987 Santa Rosa, California) was an American radio broadcast and dance
orchestra leader who flourished from 1928, while attending the University of Nevada, Reno, to the mid 1970s in the San Francisco Bay Area, where he spent most
of his professional career.
</item 65>

<item 66>
Edgar Lorch
Born in Switzerland, Lorch emigrated with his family to the United States in 1917 and became a citizen in 1932. He joined the faculty of Columbia University in
1935 and retired in 1976, although he continued to write and lecture as professor emeritus. For his reminiscences of Szeged, Edgar R. Lorch posthumously
received in 1994 the Lester R. Ford Award, with Reuben Hersh as editor.
</item 66>

<item 67>
Reed Wickner
Reed Wickner graduated from Cornell University with a B.A. degree in 1962. He then went to medical school at Georgetown University and received his M.D. degree
in 1966. He is a member of the National Academy of Sciences (NAS), the American Academy of Arts and Sciences [(AAAS)], and the American Academy of Microbiology,
and has been a fellow of the American Association for the Advancement of Science. He is (as of 2012) Chief of the Laboratory of Biochemistry and Genetics at the
National Institute of Diabetes & Digestive & Kidney Diseases, part of the National Institutes of Health. His research interests pertain to prions and amyloid
diseases.
</item 67>

<item 68>
Karl Popper
In 1937, Popper finally managed to get a position that allowed him to emigrate to New Zealand, where he became lecturer in philosophy at Canterbury University
College of the University of New Zealand in Christchurch. It was here that he wrote his influential work The Open Society and its Enemies. In Dunedin he met the
Professor of Physiology John Carew Eccles and formed a lifelong friendship with him. In 1946, after the Second World War, he moved to the United Kingdom to
become reader in logic and scientific method at the London School of Economics. Three years later, in 1949, he was appointed professor of logic and scientific
method at the University of London. Popper was president of the Aristotelian Society from 1958 to 1959. He retired from academic life in 1969, though he
remained intellectually active for the rest of his life. In 1985, he returned to Austria so that his wife could have her relatives around her during the last
months of her life; she died in November that year.
</item 68>

<item 69>
Sousa Archives and Center for American Music
The Sousa Archives and Center for American Music (SACAM) documents American music through historical artifacts and archival records in multiple formats. The
center is part of the University of Illinois at Urbana–Champaign's library system and the University of Illinois School of Music.
</item 69>

<item 70>
George Wolfman
George Wolfman was an American college baseball coach who led the California Golden Bears baseball team from 1955 through 1973, including the Bear's second
national championship in the 1957 College World Series.
</item 70>

<item 71>
James T. Schleifer
James Thomas Schleifer is an American historian, and emeritus Dean of the Mother Irene Gill Memorial Library, and professor at the College of New Rochelle.
</item 71>

<item 72>
Ernest G. McClain
Ernest Glenn McClain (August 6, 1918 Massillon, Ohio - April 25, 2014 Washington, DC) was professor emeritus of music at Brooklyn College. McClain is known for
his efforts to establish the ancient mathematical discipline of music as the means to unlock the deepest meaning of history's great religious and philosophical
texts. His writings offer a musical-mathematical explanation of crucial passages in texts of world literature, including the Bible, the Rig Veda, the Egyptian
Book of the Dead, and Plato. All of these passages deal with numbers that he claimed had either been ignored or misinterpreted throughout the centuries.
McClain's explanation is based on the meanings of these numbers within the context of the quadrivium, the four ancient mathematical disciplines of arithmetic,
music, geometry and astronomy. His discovery of identical or similar numbers and parallel mathematical constructs in Sumer, Egypt, Babylon, Palestine and
Greece, suggests the historical continuity of a common spiritual tradition linking the microcosm of the soul to the macrocosm of the universe. His work provides
much of the missing mathematical detail for what scholars often call the Music of the Spheres.
</item 72>

<item 73>
Hans Albert Einstein
Hans Albert Einstein ( ; May 14, 1904 – July 26, 1973) was a Swiss-American engineer and educator, the second child and first son of Albert Einstein and Mileva
Marić. Hans A. Einstein was a long-time professor of Hydraulic Engineering at the University of California, Berkeley.
</item 73>

<item 74>
James Watt
While working as an instrument maker at the University of Glasgow, Watt became interested in the technology of steam engines. He realised that contemporary
engine designs wasted a great deal of energy by repeatedly cooling and reheating the cylinder. Watt introduced a design enhancement, the separate condenser,
which avoided this waste of energy and radically improved the power, efficiency, and cost-effectiveness of steam engines. Eventually he adapted his engine to
produce rotary motion, greatly broadening its use beyond pumping water.
</item 74>

<item 75>
Randy Conrads
Randy Conrads attended Oregon State University, graduating in 1972 with a bachelor's degree in industrial engineering. Before founding Classmates Online, Inc.
Conrads worked for Boeing for twenty one years. Classmates.com became a very popular website and Conrads received many honors including eBusiness Report's 2001
Entrepreneur of the Year. After he left Classmates Online, Inc. Conrads went on to co-found RedWeek.com. He continues to work for this company.
</item 75>

<item 76>
Alfred North Whitehead
Whitehead has had some influence on philosophy of business administration and organizational theory. This has led in part to a focus on identifying and
investigating the effect of temporal events (as opposed to static things) within organizations through an “organization studies” discourse that accommodates a
variety of 'weak' and 'strong' process perspectives from a number of philosophers. One of the leading figures having an explicitly Whiteheadian and
panexperientialist stance towards management is Mark Dibben, who works in what he calls "applied process thought" to articulate a philosophy of management and
business administration as part of a wider examination of the social sciences through the lens of process metaphysics. For Dibben, this allows "a comprehensive
exploration of life as perpetually active experiencing, as opposed to occasional – and thoroughly passive – happening." Dibben has published two books on
applied process thought, Applied Process Thought I: Initial Explorations in Theory and Research (2008), and Applied Process Thought II: Following a Trail Ablaze
(2009), as well as other papers in this vein in the fields of philosophy of management and business ethics.
</item 76>

<item 77>
Harvard University
Harvard has been highly ranked by many university rankings. In particular, it has consistently topped the Academic Ranking of World Universities (ARWU) since
2003, and the THE World Reputation Rankings since 2011, when the first time such league tables were published. When the QS and Times were published in
partnership as the THE-QS World University Rankings during 2004-2009, Harvard had also been regarded the first in every year. The University's undergraduate
program has been continuously among the top two in the U.S. News & World Report. In 2014, Harvard topped the University Ranking by Academic Performance (URAP).
It was ranked 8th on the 2013-2014 PayScale College Salary Report and 14th on the 2013 PayScale College Education Value Rankings. From a poll done by The
Princeton Review, Harvard is the second most commonly named "dream college", both for students and parents in 2013, and was the first nominated by parents in
2009. In 2011, the Mines ParisTech : Professional Ranking World Universities ranked Harvard 1st university in the world in terms of number of alumni holding CEO
position in Fortune Global 500 companies.
</item 77>

<item 78>
Friedrich Hayek
Hayek had made contact with many at the U. of Chicago in the 1940s, with Hayek's The Road to Serfdom playing a seminal role in transforming how Milton Friedman
and others understood how society works. Hayek conducted a number in influential faculty seminars while at the U. of Chicago, and a number of academics worked
on research projects sympathetic to some of Hayek's own, such as Aaron Director, who was active in the Chicago School in helping to fund and establish what
became the "Law and Society" program in the University of Chicago Law School. Hayek, Frank Knight, Friedman and George Stigler worked together in forming the
Mont Pèlerin Society, an international forum for libertarian economists. Hayek and Friedman cooperated in support of the Intercollegiate Society of
Individualists, later renamed the Intercollegiate Studies Institute, an American student organisation devoted to libertarian ideas.
</item 78>

<item 79>
J. Mark Scearce
J. Mark Scearce was born in Edina, Missouri and grew up in neighboring Kirksville. There he graduated high school in 1979, and attended Northeast Missouri State
University (now Truman State), graduating in 1983. At NMSU he triple-majored in music theory, horn performance, and philosophy & religion.
</item 79>

<item 80>
William Coperthwaite
William Coperthwaite attended Bowdoin College in Brunswick, Maine, where he majored in art history. His extra-curricular activities included track and pole
vaulting, and he served as vice-president of the Outing Club. He later enrolled in the innovative Putney Graduate School of Teacher Education (Antioch
University New England) Master's degree program and in 1972 was awarded a Ph.D in education from Harvard University. Coperthwaite's Harvard research examined
the process of instructing groups of students on yurt construction. His dissertation was on native Alaskan culture. One of the many yurts he built leading
student groups (in 1976 on the new campus of World College West in Marin County, California) became the subject of a student-composed song; "Yurt Fever". Its
final verse concluded with "...a person can stray all over the place, but a Yurt is always a round".
</item 80>

<item 81>
Friedrich Hayek
At the University of Vienna, Hayek earned doctorates in law and political science in 1921 and 1923 respectively; and he also studied philosophy, psychology, and
economics. For a short time, when the University of Vienna closed, Hayek studied in Constantin von Monakow's Institute of Brain Anatomy, where Hayek spent much
of his time staining brain cells. Hayek's time in Monakow's lab, and his deep interest in the work of Ernst Mach, inspired Hayek's first intellectual project,
eventually published as The Sensory Order (1952). It located connective learning at the physical and neurological levels, rejecting the "sense data"
associationism of the empiricists and logical positivists. Hayek presented his work to the private seminar he had created with Herbert Furth called the
Geistkreis.
</item 81>

<item 82>
Deborah Estrin
Estrin has received numerous academic and popular recognitions for her research. She was named one of "Popular Science"'s "Brilliant 10" in 2003. In 2007, she
was elected a Fellow of the American Academy of Arts and Sciences, and in 2009 was inducted into the National Academy of Engineering. She is a fellow of the ACM
and the IEEE.
</item 82>

<item 83>
Marvin R. Sambur
Sambur was educated at the City College of New York, receiving his B.S. in electrical engineering in 1968. He then joined the technical staff of Bell Labs in
Murray Hill, New Jersey, while continuing his education. He received an M.S. in electrical engineering from the Massachusetts Institute of Technology in 1969
and a Ph.D. in electrical engineering from MIT in 1972.
</item 83>

<item 84>
Vladimir Veksler
Veksler's family moved from Zhitomir to Moscow in 1915. In 1931 he graduated from the Moscow Power Engineering Institute. He began working at the Lebedev
Physical Institute in 1936, and became involved in particle detector development and the study of cosmic rays. He participated in a number of expeditions to the
Pamir Mountains and to Mount Elbrus, which were devoted to the study of cosmic ray composition. In 1944, he began working in the field of accelerator physics,
where he became famous for the invention of the microtron, and the development of the synchrotron in independence to Edwin McMillan, pursuing the development of
modern particle accelerators.
</item 84>

<item 85>
Robert Smallwood
Smallwood moved to New Orleans where he worked for Burroughs Corporation (later Unisys after a merger with Sperry) implementing mainframe computer and document
management systems for commercial banks and the Federal Reserve Bank branch in New Orleans. Later he worked for Wang Laboratories where he implemented some of
the first commercially available document imaging systems, and law firm software.
</item 85>

<item 86>
Ken Hachikian
He received his BA in Economics and MBA from Harvard University. As a financial and operating executive, he worked for 9 years with The Boston Consulting Group,
advising Fortune 1000 companies on corporate, financial and operational strategies. From 1991 to 1994, Hachikian served as President of LINC Scientific Leasing,
Inc., and, from 1983 to 1989, as President and CEO of Wellesley Medical Management, Inc. He is the Board Chairman of the Cambridge Heart, Inc.
</item 86>

<item 87>
George Adams (musician)
George Rufus Adams (April 29, 1940 Covington, Georgia – November 14, 1992 New York City) was an American jazz musician who played tenor saxophone, flute and
bass clarinet. He is best known for his work with Charles Mingus, Gil Evans, Roy Haynes and in the quartet he co-led with pianist Don Pullen, featuring bassist
Cameron Brown and drummer Dannie Richmond. He was also known for his idiosyncratic singing.
</item 87>

<item 88>
Frederick Winslow Taylor
Frederick Winslow Taylor Taylor circa 1900 March 20, 1856 (1856 - 03 - 20) Philadelphia, Pennsylvania, U.S. March 21, 1915 (1915 - 03 - 21) (aged 59)
Philadelphia, Pennsylvania, U.S. Cause of death Pneumonia Resting place West Laurel Hill Cemetery Bala Cynwyd, Pennsylvania, U.S. Nationality American Education
Phillips Exeter Academy Alma mater Stevens Institute of Technology (BS) Occupation Efficiency expert Management consultant Known for ``Father ''of the
Scientific management & Efficiency Movement, Father of Industrial Engineering Home town Germantown, Philadelphia, Pennsylvania Spouse (s) Louise M. Spooner
Children Kempton, Robert and Elizabeth (all adopted orphans) Parent (s) Franklin Taylor Emily Annette Winslow Awards Elliott Cresson Medal (1902)
</item 88>

<item 89>
Manny Machado
Manuel Arturo Machado (Spanish: (maˈtʃaðo); born July 6, 1992) is a Dominican - American professional baseball third baseman and shortstop for the Baltimore
Orioles of Major League Baseball (MLB). He was very highly recruited from an early age and attended Brito High School in Miami and was drafted by the Orioles
with the third overall pick in the 2010 Major League Baseball draft. He bats and throws right - handed. He was raised in Miami, Florida.
</item 89>

<item 90>
Abraham Maslow
Abraham Harold Maslow (/ ˈmæzloʊ /; April 1, 1908 -- June 8, 1970) was an American psychologist who was best known for creating Maslow's hierarchy of needs, a
theory of psychological health predicated on fulfilling innate human needs in priority, culminating in self - actualization. Maslow was a psychology professor
at Alliant International University, Brandeis University, Brooklyn College, New School for Social Research, and Columbia University. He stressed the importance
of focusing on the positive qualities in people, as opposed to treating them as a ``bag of symptoms. ''A Review of General Psychology survey, published in 2002,
ranked Maslow as the tenth most cited psychologist of the 20th century.
</item 90>

<item 91>
Friedrich Hayek
With the help of Mises, in the late 1920s Hayek founded and served as director of the Austrian Institute for Business Cycle Research, before joining the faculty
of the London School of Economics (LSE) in 1931 at the behest of Lionel Robbins. Upon his arrival in London, Hayek was quickly recognised as one of the leading
economic theorists in the world, and his development of the economics of processes in time and the co-ordination function of prices inspired the ground-breaking
work of John Hicks, Abba Lerner, and many others in the development of modern microeconomics.
</item 91>

<item 92>
Sound barrier
One of the highest recorded instrumented Mach numbers attained for a propeller aircraft is the Mach 0.891 for a Spitfire PR XI, flown during dive tests at the
Royal Aircraft Establishment, Farnborough in April 1944. The Spitfire, a photo - reconnaissance variant, the Mark XI, fitted with an extended 'rake type'
multiple pitot system, was flown by Squadron Leader J.R. Tobin to this speed, corresponding to a corrected true airspeed (TAS) of 606 mph. In a subsequent
flight, Squadron Leader Anthony Martindale achieved Mach 0.92, but it ended in a forced landing after over - revving damaged the engine.
</item 92>

<item 93>
Vytautas Bacevičius
Vytautas Bacevičius (born Vytautas Bacewicz in Łódź, Poland (then Russian Empire), 9 September 1905 – New York City, United States, 15 January 1970) was a
Lithuanian composer of radical and modernistic leanings. Most of his works are in an atonal idiom of his own devising. He developed a theory of 'cosmic music'
and came to regard Schoenberg's 12-note music as out-dated, regarding himself as a successor to Scriabin, André Jolivet and Varèse.
</item 93>

<item 94>
William Alfred
William Alfred (August 16, 1922 – May 20, 1999) was a playwright and Professor of English literature at Harvard University. He was born in Brooklyn, New York,
and served in the Army tank corps and quartermaster's corps in World War II. He received a B.A. from Brooklyn College in 1948, and received an M.A. in English
from Harvard in 1949. He earned his Ph.D. at Harvard in 1954. He began teaching at Harvard that same year and was appointed full professor in 1963, and in 1980
named Abbott Lawrence Lowell Professor of the Humanities. He retired in 1991.
</item 94>

<item 95>
Jim McIntyre (basketball)
Reverend James McIntyre (1927 – December 10, 2005) was an American basketball player for the University of Minnesota from 1945–46 to 1948–49. A native of
Minneapolis, Minnesota, he led Patrick Henry High School to two state championships before becoming a two-time consensus All-American at Minnesota. McIntyre is
recognized as being the University of Minnesota's first true "big man." Standing at and playing the center position, he was especially large for players of the
late 1940s era. During his career, he was a two-time First Team All-Big Ten Conference and one-time Second Team All-Big Ten selection. McIntyre scored
1,223 points and had set a then-single season Minnesota scoring record of 360 points.
</item 95>

<item 96>
Eugene Paul Nassar
Nassar was founder and former Director of the Ethnic Heritage Studies Center at Utica College. His Papers, which include many items—such as notices and reviews
of his work— are housed in the Archives of Utica College.
</item 96>

<item 97>
Simon Blackburn
He retired as the professor of philosophy at the University of Cambridge in 2011, but remains a distinguished research professor of philosophy at the University
of North Carolina at Chapel Hill, teaching every fall semester. He is also a Fellow of Trinity College, Cambridge, and a member of the professoriate of New
College of the Humanities. He was previously a Fellow of Pembroke College, Oxford and has also taught full-time at the University of North Carolina as an Edna
J. Koury Professor. He is a former president of the Aristotelian Society, having served the 2009–2010 term. He was elected a Fellow of the British Academy in
2002 and a Foreign Honorary Fellow of the American Academy of Arts & Sciences in 2008.
</item 97>

<item 98>
Katsuaki Watanabe
Watanabe, who earned a degree in economics from Tokyo's Keio University, joined Toyota upon graduating from that university in 1964.
</item 98>

<item 99>
Thomas Karsten
Raised in a well-educated family, young Thomas Karsten developed progressive and liberal ideas. His father was a professor in philosophy and a university
vice-chancellor, while his sister was the first woman in the Netherlands to study chemistry. Thomas Karsten enrolled at the Delft Polytechnische School
(precursor of the Delft University of Technology) in the Netherlands and initially studied mechanical engineering, before changing to structural engineering
following major institutional reforms to the school. Karsten was not among the leaders in his study, but he graduated from a faculty that had only produced
between 3 and 10 graduates until 1920.
</item 99>

<item 100>
Charles A. Kraus
He was awarded several medals from the American Chemical Society, including the Priestley Medal in 1950. He was awarded the Franklin Medal in 1938, the Navy
Distinguished Public Service Award in 1948, and the Willard Gibbs Award in 1935.
</item 100>
=== END ITEM id=405a922f667b74b0 ===
