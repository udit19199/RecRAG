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

=== ITEM id=01fc2d2e631ad6e7 ===
Gold sentences and facts:
Sentence 0: The University of Warsaw was established in 1816, when the partitions of Poland separated Warsaw from the oldest and most influential Polish academic center, in Kraków. Warsaw University of Technology is the second academic school of technology in the country, and one of the largest in East-Central Europe, employing 2,000 professors. Other institutions for higher education include the Medical University of Warsaw, the largest medical school in Poland and one of the most prestigious, the National Defence University, highest military academic institution in Poland, the Fryderyk Chopin University of Music the oldest and largest music school in Poland, and one of the largest in Europe, the Warsaw School of Economics, the oldest and most renowned economic university in the country, and the Warsaw University of Life Sciences the largest agricultural university founded in 1818.
  Fact 0.0: The University of Warsaw was established in 1816.
  Fact 0.1: The University of Warsaw was established when the partitions of Poland separated Warsaw from the oldest and most influential Polish academic center, in Krakow.
  Fact 0.2: Warsaw University of Technology is the second academic school of technology in the country.
  Fact 0.3: Warsaw University of Technology is one of the largest such schools in East-Central Europe.
  Fact 0.4: Warsaw University of Technology employs 2,000 professors.
  Fact 0.5: The Medical University of Warsaw is the largest medical school in Poland.
  Fact 0.6: The Medical University of Warsaw is one of the most prestigious medical schools in Poland.
  Fact 0.7: The National Defence University is the highest military academic institution in Poland.
  Fact 0.8: The Fryderyk Chopin University of Music is the oldest music school in Poland.
  Fact 0.9: The Fryderyk Chopin University of Music is the largest music school in Poland.
  Fact 0.10: The Fryderyk Chopin University of Music is one of the largest music schools in Europe.
  Fact 0.11: The Warsaw School of Economics is the oldest economic university in the country.
  Fact 0.12: The Warsaw School of Economics is the most renowned economic university in the country.
  Fact 0.13: The Warsaw University of Life Sciences is the largest agricultural university in Poland.
  Fact 0.14: The Warsaw University of Life Sciences was founded in 1818.
Sentence 1: After having served in the Army, he was appointed in 1756 ambassador in Vienna, to emperor Francis I and to queen Maria Theresa of Hungary. In 1761, he was plenipotentiary to the Augsburg convention.
  Fact 1.0: He served in the Army before being appointed in 1756 ambassador in Vienna.
  Fact 1.1: He was appointed in 1756 ambassador to emperor Francis I.
  Fact 1.2: He was appointed in 1756 ambassador to queen Maria Theresa of Hungary.
  Fact 1.3: In 1761, he was plenipotentiary to the Augsburg convention.
Sentence 2: Jewish communities were expelled from England in 1290 and from France in 1306. Although some were allowed back into France, most were not, and many Jews emigrated eastwards, settling in Poland and Hungary. The Jews were expelled from Spain in 1492, and dispersed to Turkey, France, Italy, and Holland. The rise of banking in Italy during the 13th century continued throughout the 14th century, fuelled partly by the increasing warfare of the period and the needs of the papacy to move money between kingdoms. Many banking firms loaned money to royalty, at great risk, as some were bankrupted when kings defaulted on their loans.[AE]
  Fact 2.0: Jewish communities were expelled from England in 1290.
  Fact 2.1: Jewish communities were expelled from France in 1306.
  Fact 2.2: Although some Jews were allowed back into France, most were not.
  Fact 2.3: Many Jews emigrated eastwards, settling in Poland and Hungary.
  Fact 2.4: The Jews were expelled from Spain in 1492.
  Fact 2.5: Jews expelled from Spain were dispersed to Turkey, France, Italy, and Holland.
  Fact 2.6: The rise of banking in Italy during the 13th century continued throughout the 14th century.
  Fact 2.7: The rise of banking in Italy was fuelled partly by the increasing warfare of the period.
  Fact 2.8: The rise of banking in Italy was fuelled partly by the needs of the papacy to move money between kingdoms.
  Fact 2.9: Many banking firms loaned money to royalty, at great risk.
  Fact 2.10: Some banking firms were bankrupted when kings defaulted on their loans.
Sentence 3: He was born in Liège, Belgium, to Antoine, comte de Mercy-Argenteau, and entered the diplomatic service of Austria in Paris in the train of Reichsfürst Kaunitz. He became Austrian minister in Turin at the court of King Charles Emmanuel III of Sardinia, in St. Petersburg at the court of Catherine the Great, and then Paris at the court of King Louis XV of France in 1766. In Paris, his first work was to strengthen the alliance between France and Austria, which was cemented in 1770 by the marriage of the dauphin, afterwards Louis XVI, with Archduchess Maria Antonia of Austria, youngest daughter of Empress Maria Theresa, afterwards known as Queen Marie Antoinette. When Louis and Marie Antoinette ascended the throne of France in 1774, Mercy-Argenteau became one of the most powerful personages at the French court due to his influence over Marie-Antoinette, which made her unpopular with the French nobility and French people. He was in Paris during the turbulent years that led up to the French Revolution, and gave powerful aid to the finance ministers Loménie de Brienne and Necker. In 1792, he became governor-general of the Austrian Netherlands, which had just been reduced to obedience by Austria. There, his ability and experience made him a very successful ruler. Although at first in favor of moderate courses, Mercy-Argenteau supported the action of Austria in making war upon its former ally after the outbreak of the French Revolution, and in July 1794, he was appointed Austrian ambassador to Britain, but he died a few days after his arrival in London.
  Fact 3.0: He was born in Liege, Belgium.
  Fact 3.1: His father was Antoine, comte de Mercy-Argenteau.
  Fact 3.2: He entered the diplomatic service of Austria in Paris in the train of Reichsfurst Kaunitz.
  Fact 3.3: He became Austrian minister in Turin at the court of King Charles Emmanuel III of Sardinia.
  Fact 3.4: He became Austrian minister in St. Petersburg at the court of Catherine the Great.
  Fact 3.5: He then became Austrian minister in Paris at the court of King Louis XV of France in 1766.
  Fact 3.6: In Paris, his first work was to strengthen the alliance between France and Austria.
  Fact 3.7: The France-Austria alliance was cemented in 1770 by the marriage of the dauphin, afterwards Louis XVI, with Archduchess Maria Antonia of Austria.
  Fact 3.8: Archduchess Maria Antonia was the youngest daughter of Empress Maria Theresa.
  Fact 3.9: Archduchess Maria Antonia was afterwards known as Queen Marie Antoinette.
  Fact 3.10: When Louis and Marie Antoinette ascended the throne of France in 1774, Mercy-Argenteau became one of the most powerful personages at the French court.
  Fact 3.11: Mercy-Argenteau's power at the French court was due to his influence over Marie-Antoinette.
  Fact 3.12: Mercy-Argenteau's influence over Marie-Antoinette made her unpopular with the French nobility and French people.
  Fact 3.13: He was in Paris during the turbulent years that led up to the French Revolution.
  Fact 3.14: He gave powerful aid to the finance ministers Loménie de Brienne and Necker.
  Fact 3.15: In 1792, he became governor-general of the Austrian Netherlands.
  Fact 3.16: The Austrian Netherlands had just been reduced to obedience by Austria.
  Fact 3.17: His ability and experience made him a very successful ruler of the Austrian Netherlands.
  Fact 3.18: Although at first in favor of moderate courses, Mercy-Argenteau supported the action of Austria in making war upon its former ally after the outbreak of the French Revolution.
  Fact 3.19: In July 1794, Mercy-Argenteau was appointed Austrian ambassador to Britain.
  Fact 3.20: Mercy-Argenteau died a few days after his arrival in London.

Retrieved items:
<item 1>
Ashkenazi Jews
France's blended Jewish community is typical of the cultural recombination that is going on among Jews throughout the world. Although France expelled its
original Jewish population in the Middle Ages, by the time of the French Revolution, there were two distinct Jewish populations. One consisted of Sephardic
Jews, originally refugees from the Inquisition and concentrated in the southwest, while the other community was Ashkenazi, concentrated in formerly German
Alsace, and speaking mainly Yiddish. The two communities were so separate and different that the National Assembly emancipated them separately in 1790 and 1791.
</item 1>

<item 2>
Middle Ages
Jewish communities were expelled from England in 1290 and from France in 1306. Although some were allowed back into France, most were not, and many Jews
emigrated eastwards, settling in Poland and Hungary. The Jews were expelled from Spain in 1492, and dispersed to Turkey, France, Italy, and Holland. The rise of
banking in Italy during the 13th century continued throughout the 14th century, fuelled partly by the increasing warfare of the period and the needs of the
papacy to move money between kingdoms. Many banking firms loaned money to royalty, at great risk, as some were bankrupted when kings defaulted on their
loans.[AE]
</item 2>

<item 3>
Armenia
Foreign students' department for Armenian diaspora established in 1957 later was enlarged and the enrollment of foreign students began. Nowadays the YSMU is a
Medical Institution corresponding to international requirements, trains medical staff for not only Armenia and neighbor countries, i.e. Iran, Syria, Lebanon,
Georgia, but also many other leading countries all over the world. A great number of foreign students from India, Nepal, Sri Lanka, the USA and Russian
Federation study together with Armenian students. Nowadays the university is ranked among famous higher Medical Institutions and takes its honorable place in
the World Directory of Medical Schools published by the WHO.
</item 3>

<item 4>
London
London is home to five major medical schools – Barts and The London School of Medicine and Dentistry (part of Queen Mary), King's College London School of
Medicine (the largest medical school in Europe), Imperial College School of Medicine, UCL Medical School and St George's, University of London – and has a large
number of affiliated teaching hospitals. It is also a major centre for biomedical research, and three of the UK's five academic health science centres are based
in the city – Imperial College Healthcare, King's Health Partners and UCL Partners (the largest such centre in Europe).
</item 4>

<item 5>
Strasbourg
The Bibliothèque nationale et universitaire (BNU) is, with its collection of more than 3,000,000 titles, the second largest library in France after the
Bibliothèque nationale de France. It was founded by the German administration after the complete destruction of the previous municipal library in 1871 and holds
the unique status of being simultaneously a students' and a national library. The Strasbourg municipal library had been marked erroneously as "City Hall" in a
French commercial map, which had been captured and used by the German artillery to lay their guns. A librarian from Munich later pointed out "...that the
destruction of the precious collection was not the fault of a German artillery officer, who used the French map, but of the slovenly and inaccurate scholarship
of a Frenchman."
</item 5>

<item 6>
Huguenots
The revocation forbade Protestant services, required education of children as Catholics, and prohibited emigration. It proved disastrous to the Huguenots and
costly for France. It precipitated civil bloodshed, ruined commerce, and resulted in the illegal flight from the country of hundreds of thousands of
Protestants, many of whom became intellectuals, doctors and business leaders in Britain as well as Holland, Prussia, and South Africa. Four thousand emigrated
to the North American colonies, where they settled in New York and Virginia, especially. The English welcomed the French refugees, providing money from both
government and private agencies to aid their relocation. Those Huguenots who stayed in France became Catholics and were called "new converts".
</item 6>

<item 7>
Washington University in St. Louis
In the 2015 US News & World Report America's Best Graduate Schools, the law school is ranked 18th nationally, out of over 180 law schools. In particular, its
Clinical Education Program is currently ranked 4th in the nation. This year, the median score placed the average student in the 96th percentile of test takers.
The law school offers a full-time day program, beginning in August, for the J.D. degree. The law school is located in a state-of-the-art building,
Anheuser-Busch Hall (opened in 1997). The building combines traditional architecture, a five-story open-stacks library, an integration of indoor and outdoor
spaces, and the latest wireless and other technologies. National Jurist ranked Washington University 4th among the "25 Most Wired Law Schools."
</item 7>

<item 8>
Mexico City
The National Autonomous University of Mexico (UNAM), located in Mexico City, is the largest university on the continent, with more than 300,000 students from
all backgrounds. Three Nobel laureates, several Mexican entrepreneurs and most of Mexico's modern-day presidents are among its former students. UNAM conducts
50% of Mexico's scientific research and has presence all across the country with satellite campuses, observatories and research centres. UNAM ranked 74th in the
Top 200 World University Ranking published by Times Higher Education (then called Times Higher Education Supplement) in 2006, making it the highest ranked
Spanish-speaking university in the world. The sprawling main campus of the university, known as Ciudad Universitaria, was named a World Heritage Site by UNESCO
in 2007.
</item 8>

<item 9>
Washington University in St. Louis
In 2013, Washington University received a record 30,117 applications for a freshman class of 1,500 with an acceptance rate of 13.7%. More than 90% of incoming
freshmen whose high schools ranked were ranked in the top 10% of their high school classes. In 2006, the university ranked fourth overall and second among
private universities in the number of enrolled National Merit Scholar freshmen, according to the National Merit Scholar Corporation's annual report. In 2008,
Washington University was ranked #1 for quality of life according to The Princeton Review, among other top rankings. In addition, the Olin Business School's
undergraduate program is among the top 4 in the country. The Olin Business School's undergraduate program is also among the country's most competitive,
admitting only 14% of applicants in 2007 and ranking #1 in SAT scores with an average composite of 1492 M+CR according to BusinessWeek.
</item 9>

<item 10>
Houston
The Baylor College of Medicine has annually been considered within the top ten medical schools in the nation; likewise, the MD Anderson Cancer Center has
consistently ranked as one of the top two U.S. hospitals specializing in cancer care by U.S. News & World Report since 1990. The Menninger Clinic, a renowned
psychiatric treatment center, is affiliated with Baylor College of Medicine and The Methodist Hospital System. With hospital locations nationwide and
headquarters in Houston, the Triumph Healthcare hospital system is the third largest long term acute care provider nationally.
</item 10>

<item 11>
Franco-Prussian War
In addition, the Prussian military education system was superior to the French model; Prussian staff officers were trained to exhibit initiative and independent
thinking. Indeed, this was Moltke's expectation. The French, meanwhile, suffered from an education and promotion system that stifled intellectual development.
According to the military historian Dallas Irvine, the system "was almost completely effective in excluding the army's brain power from the staff and high
command. To the resulting lack of intelligence at the top can be ascribed all the inexcusable defects of French military policy."
</item 11>

<item 12>
John Darsee
John Darsee obtained his undergraduate education at the University of Notre Dame, then went to medical school at Indiana University, where he received a degree
in 1974.
</item 12>

<item 13>
UC Davis School of Veterinary Medicine
The University of California, Davis, School of Veterinary Medicine is the largest veterinary school in the United States and is currently ranked #1 among
veterinary schools in the USA by US News & World report. In addition it is ranked 1st in the world according to the QS World University Rankings for two
consecutive years: 2015 and 2016. Established in 1948, the school is the primary health resource for California's various animal populations. It is located in
the southwest corner of the main campus of the University of California, Davis. The current Dean of Veterinary Medicine is Dr. Michael Lairmore.
</item 13>

<item 14>
Medical College of Georgia
The Medical College of Georgia (often referred to as MCG) is the flagship medical school of the University System of Georgia, the state's only public medical
school, and one of the top 10 largest medical schools in the United States. Established in 1828 as the Medical Academy of Georgia, MCG is the oldest and
founding school of Augusta University. It is the third - oldest medical school in the Southeast and the 13th oldest in the nation. With 22 departments, it
offers both a Doctor of Medicine (MD) as well as MD - PhD, MD - MPH, and MD - MBA degrees. Its ranking in research is # 83, and its ranking in primary care is
Not Published.
</item 14>

<item 15>
Switzerland
There are 12 universities in Switzerland, ten of which are maintained at cantonal level and usually offer a range of non-technical subjects. The first
university in Switzerland was founded in 1460 in Basel (with a faculty of medicine) and has a tradition of chemical and medical research in Switzerland. The
biggest university in Switzerland is the University of Zurich with nearly 25,000 students. The two institutes sponsored by the federal government are the ETHZ
in Zürich (founded 1855) and the EPFL in Lausanne (founded 1969 as such, formerly an institute associated with the University of Lausanne) which both have an
excellent international reputation.[note 10]
</item 15>

<item 16>
Florimond Claude, Comte de Mercy-Argenteau
He was born in Liège, Belgium, to Antoine, comte de Mercy-Argenteau, and entered the diplomatic service of Austria in Paris in the train of Reichsfürst Kaunitz.
He became Austrian minister in Turin at the court of King Charles Emmanuel III of Sardinia, in St. Petersburg at the court of Catherine the Great, and then
Paris at the court of King Louis XV of France in 1766. In Paris, his first work was to strengthen the alliance between France and Austria, which was cemented in
1770 by the marriage of the dauphin, afterwards Louis XVI, with Archduchess Maria Antonia of Austria, youngest daughter of Empress Maria Theresa, afterwards
known as Queen Marie Antoinette. When Louis and Marie Antoinette ascended the throne of France in 1774, Mercy-Argenteau became one of the most powerful
personages at the French court due to his influence over Marie-Antoinette, which made her unpopular with the French nobility and French people.
</item 16>

<item 17>
Huguenots
Prince Louis de Condé, along with his sons Daniel and Osias,[citation needed] arranged with Count Ludwig von Nassau-Saarbrücken to establish a Huguenot
community in present-day Saarland in 1604. The Count supported mercantilism and welcomed technically skilled immigrants into his lands, regardless of their
religion. The Condés established a thriving glass-making works, which provided wealth to the principality for many years. Other founding families created
enterprises based on textiles and such traditional Huguenot occupations in France. The community and its congregation remain active to this day, with
descendants of many of the founding families still living in the region. Some members of this community emigrated to the United States in the 1890s.
</item 17>

<item 18>
Hochschule für die Wissenschaft des Judentums
Hochschule für die Wissenschaft des Judentums, or Higher Institute for Jewish Studies, was a rabbinical seminary, established in Berlin in 1872 and closed down
by the Nazi government of Germany in 1942. Upon the order of the government, the name was officially changed (1883–1923 and 1933–42) to Lehranstalt für die
Wissenschaft des Judentums.
</item 18>

<item 19>
Ashkenazi Jews
Historical records show evidence of Jewish communities north of the Alps and Pyrenees as early as the 8th and 9th century. By the 11th century Jewish settlers,
moving from southern European and Middle Eastern centers, appear to have begun to settle in the north, especially along the Rhine, often in response to new
economic opportunities and at the invitation of local Christian rulers. Thus Baldwin V, Count of Flanders, invited Jacob ben Yekutiel and his fellow Jews to
settle in his lands; and soon after the Norman Conquest of England, William the Conqueror likewise extended a welcome to continental Jews to take up residence
there. Bishop Rüdiger Huzmann called on the Jews of Mainz to relocate to Speyer. In all of these decisions, the idea that Jews had the know-how and capacity to
jump-start the economy, improve revenues, and enlarge trade seems to have played a prominent role. Typically Jews relocated close to the markets and churches in
town centres, where, though they came under the authority of both royal and ecclesiastical powers, they were accorded administrative autonomy.
</item 19>

<item 20>
Alexander Gerschenkron
Born in Odessa, then part of the Russian Empire, Gerschenkron fled the country during the Russian Civil War in 1920 to Austria, where he attended the University
of Vienna, earning a doctorate in 1928. After the Anschluss in 1938, he emigrated to the United States.
</item 20>
=== END ITEM id=01fc2d2e631ad6e7 ===
