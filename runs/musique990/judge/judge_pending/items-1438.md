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

=== ITEM id=8eada692556c3d4f ===
Gold sentences and facts:
Sentence 0: Rosaline Patricia Irorefe Bozimo (born 1 January 1946) is a Nigerian lawyer who was appointed Chief Justice of Delta State with effect from 23 March 2003. She retired on 1 January 2011 and was succeeded by Honorable Justice Abiodun Smith.
  Fact 0.0: Rosaline Patricia Irorefe Bozimo was born on 1 January 1946.
  Fact 0.1: Rosaline Patricia Irorefe Bozimo is a Nigerian lawyer.
  Fact 0.2: Rosaline Patricia Irorefe Bozimo was appointed Chief Justice of Delta State with effect from 23 March 2003.
  Fact 0.3: Rosaline Patricia Irorefe Bozimo retired on 1 January 2011.
  Fact 0.4: Rosaline Patricia Irorefe Bozimo was succeeded by Honorable Justice Abiodun Smith.
Sentence 1: Tebesa Nemine (born 8 February 1986 in Delta State, Nigeria) is a competitive swimmer from Nigeria and an aspiring Olympian. He is best known for winning 12 gold medals and one silver medal at the KADA 2009 Nigerian National Sports Festival in Kaduna.
  Fact 1.0: Tebesa Nemine was born on 8 February 1986 in Delta State, Nigeria.
  Fact 1.1: Tebesa Nemine is a competitive swimmer from Nigeria.
  Fact 1.2: Tebesa Nemine is an aspiring Olympian.
  Fact 1.3: Tebesa Nemine is best known for winning 12 gold medals at the KADA 2009 Nigerian National Sports Festival in Kaduna.
  Fact 1.4: Tebesa Nemine is best known for winning one silver medal at the KADA 2009 Nigerian National Sports Festival in Kaduna.

Retrieved items:
<item 1>
Turmequé
Turmequé is a town and municipality in the Colombian Department of Boyacá, part of the subregion of the Márquez Province. Turmequé is located at northeast from
the capital Bogotá. The municipality borders Ventaquemada in the west, in the east Úmbita, in the north Nuevo Colón and in the south the municipality
Villapinzón of the department of Cundinamarca.
</item 1>

<item 2>
Julio Terrazas Sandoval
Julio Terrazas Sandoval (March 7, 1936 – December 9, 2015) was a Cardinal Priest and Archbishop Emeritus of the Roman Catholic Archdiocese of Santa Cruz de la
Sierra in the Roman Catholic Church.
</item 2>

<item 3>
Tamanique
Tamanique is a municipality in the La Libertad department of El Salvador, about 17 miles northwest of El Puerto La Libertad. Tamanique is known for coffee
growing and avocado trees. Its population is 5,000 (including surrounding areas).
</item 3>

<item 4>
GETEC Arena
The GETEC Arena (until 2011: ""Bördelandhalle"") is an indoor sporting arena located in Magdeburg, Germany. The maximum capacity of the arena is 8,071 people
for handball games and 8,820 for boxing matches. It is the current home to SC Magdeburg's Handball-Bundesliga team.
</item 4>

<item 5>
Pinedjem I
Pinedjem I was the High Priest of Amun at Thebes in Ancient Egypt from 1070 to 1032 BC and the "de facto" ruler of the south of the country from 1054 BC. He was
the son of the High Priest Piankh. However, many Egyptologists today believe that the succession in the Amun priesthood actually ran from Piankh to Herihor to
Pinedjem I.
</item 5>

<item 6>
Ahmose-Henuttamehu
Ahmose-Henuttamehu was a daughter of Pharaoh Seqenenre Tao by his sister-wife Ahmose Inhapy. She was probably married to her half-brother Pharaoh Ahmose I,
since her titles include King’s Wife ("hmt-nisw"), Great King’s Wife ("hmt-niswt-wrt"), King’s Daughter ("s3t-niswt") and King’s Sister ("snt-niswt").
Ahmose-Henuttamehu was a half-sister to the Great Royal Wife and God's Wife of Amun Ahmose-Nefertari.
</item 6>

<item 7>
Kis-Küküllő County
Kis-Küküllő was an administrative county (comitatus) of the Kingdom of Hungary. Its territory is now in central Romania (central Transylvania). Kis-Küküllő is
the Hungarian name for the Târnava Mică River. The capital of the county was "Dicsőszentmárton" (now Târnăveni).
</item 7>

<item 8>
Jonathan Lippman
Jonathan Lippman (born May 19, 1945) is an American jurist who served as Chief Judge of the New York Court of Appeals from 2009 through 2015. He is currently Of
Counsel in the Litigation & Trial Department of Latham & Watkins’ New York office.
</item 8>

<item 9>
Teufelsbäder
The Teufelsbäder ("Devil's Baths") is the name of a moor landscape near Osterode am Harz in the Harz Mountains of central Germany. It lies within the nature
reserve of the same name southeast of Augustental on the B 243 federal road.
</item 9>

<item 10>
Sino-Tibetan relations during the Ming dynasty
Wang and Nyima state that after the official title "Education Minister" was granted to Tai Situ Changchub Gyaltsen (1302–1364) by the Yuan court, this title
appeared frequently with his name in various Tibetan texts, while his Tibetan title "Degsi" (sic properly sde-srid or desi) is seldom mentioned. Wang and Nyima
take this to mean that "even in the later period of the Yuan dynasty, the Yuan imperial court and the Phagmodrupa Dynasty maintained a Central-local government
relation." The Tai Situpa is even supposed to have written in his will: "In the past I received loving care from the emperor in the east. If the emperor
continues to care for us, please follow his edicts and the imperial envoy should be well received."
</item 10>

<item 11>
East Timor
34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli
Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese
Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National
Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October
1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 /
sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,
</item 11>

<item 12>
Taddeo d'Este
Taddeo d'Este died suddenly while attempting to take Mozzanica on 21 June 1448. His state funeral was held in Brescia.
</item 12>

<item 13>
Château de Chalmazel
The Château de Chalmazel, or Château des Talaru is a castle situated in the "commune" of Chalmazel, in the Loire "département" of France. It is located in the
Haut-Forez, between the towns of Saint-Étienne and Thiers. Its name in medieval times was "Saint-Jehan-des-Neiges". The castle dominates the valley of the
Lignon and it was built to be an impregnable fortress on the instructions of the Count of Forez.
</item 13>

<item 14>
Sino-Tibetan relations during the Ming dynasty
Chen Qingying, Professor of History and Director of the History Studies Institute under the China Tibetology Research Center in Beijing, writes that the Ming
court conferred new official positions on ex-Yuan Tibetan leaders of the Phachu Kargyu and granted them lower-ranking positions. Of the county (zong or dzong)
leaders of Neiwo Zong and Renbam Zong, Chen states that when "the Emperor learned the actual situation of the Phachu Kargyu, the Ming court then appointed the
main Zong leaders to be senior officers of the Senior Command of Dbus and Gtsang." The official posts that the Ming court established in Tibet, such as senior
and junior commanders, offices of Qianhu (in charge of 1,000 households), and offices of Wanhu (in charge of 10,000 households), were all hereditary positions
according to Chen, but he asserts that "the succession of some important posts still had to be approved by the emperor," while old imperial mandates had to be
returned to the Ming court for renewal.
</item 14>

<item 15>
Guijo de Santa Bárbara
Guijo de Santa Bárbara is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2005 census (INE), the municipality has a
population of 429 inhabitants.
</item 15>

<item 16>
Osorkon III
Usermaatre Setepenamun Osorkon III Si-Ese was Pharaoh of Egypt in the 8th Century BC. He is the same person as the Crown Prince and High Priest of Amun Osorkon
B, son of Takelot II by his Great Royal Wife Karomama II. Prince Osorkon B is best attested by his Chronicle—which consists of a series of texts documenting his
activities at Thebes—on the Bubastite Portal at Karnak.  He later reigned as king Osorkon III in Upper Egypt for twenty-eight years after defeating the rival
forces of Pedubast I/Shoshenq VI who had apparently resisted the authority of his father here. Osorkon ruled the last five years of his reign in coregency with
his son, Takelot III, according to Karnak Nile Level Text No. 13. Osorkon III's formal titulary was long and elaborate: Usermaatre Setepenamun, Osorkon Si-Ese
Meryamun, Netjer-Heqa-waset.
</item 16>

<item 17>
Néria Lúcio Buzatto
Néria Lúcio Buzatto (born January 13, 1980, in Monte Santo de Minas) is a lawyer and politician of Brazil. She is affiliated with the Workers Party (Partido dos
Trabalhadores) (PT). She was a councilor in Patrocinio Paulista, she served for 2 terms and is currently vice mayor of Patrocinio Paulista. She was the first
woman to be elected vice mayor of Patrocinio Paulista and the first African-Brazilian to be councilor and mayor of this town. Her mandate was the year of 2007.
</item 17>

<item 18>
TEMSA
TEMSA Global is a coach, bus and light truck manufacturer located in Adana, Turkey. The company is part of the Sabancı Group, a large Turkish industrial and
commercial conglomerate. TEMSA is a member of the Turkish Automotive Manufacturers Association. Temsa's Adana plant has an annual production capacity of 11,500
vehicles; 4,000 buses and coaches and 7,500 light trucks.
</item 18>

<item 19>
R. Banumathi
R. Banumathi (born 20 July 1955) is a judge of the Supreme Court of India. She is from Tamil Nadu and the sixth woman to be a Judge of the Indian Supreme Court.
Earlier, she had served as the Chief Justice of Jharkhand High Court and judge at Madras High Court.
</item 19>

<item 20>
Tejo Power Station (history)
The location chosen for this new building was plotted where the original Tejo Power Station still stood. Despite being made up of a combination of workshops and
warehouses, before demolishing it, a new location had to be found to accommodate these roles that were complementary but indispensable to the plant's operation.
Thus the decision was made to purchase the property and buildings where the old sugar refinery Senna Sugar Estates, Ltd. (owned by the "Companhia de Açúcar de
Moçambique" - Mozambique Sugar Company¬) used to lie, located on the power station's east side.
</item 20>

<item 21>
Endegagn
Endegagn is one of the woredas in the Southern Nations, Nationalities, and Peoples' Region of Ethiopia. This woreda is named after the Endegagn dialect of Inor
language spoken by Gurage people. Part of the Gurage Zone, Endegagn is bordered on the southeast by the Silt'e Zone, on the southwest by Hadiya Zone, on the
north by Enemorina Eaner, on the north by the Oromia Region, on the northeast by Sodo, and on the northeast by Geta. Endegagn was separated from the Enemorina
Eaner woreda.
</item 21>

<item 22>
Brian Noble (bishop)
Brian Michael Noble (born 11 April 1936) is an English prelate who served in the Roman Catholic Church as the Bishop of Shrewsbury from 1995 to 2010.
</item 22>

<item 23>
Tzelafon
Tzelafon () is a moshav in central Israel. Located to the north of Beit Shemesh, it falls under the jurisdiction of Mateh Yehuda Regional Council. In it had a
population of .
</item 23>

<item 24>
Keturah
Keturah (Hebrew: קְטוּרָה ‎, Modern Ktura, Tiberian Qəṭûrā; possibly meaning ``incense '') was a concubine and wife of the Biblical patriarch Abraham. According
to the Book of Genesis, Abraham married Keturah after the death of his first wife, Sarah. Abraham and Keturah had six sons.
</item 24>

<item 25>
Thuringia
Some reordering of the Thuringian states occurred during the German Mediatisation from 1795 to 1814, and the territory was included within the Napoleonic
Confederation of the Rhine organized in 1806. The 1815 Congress of Vienna confirmed these changes and the Thuringian states' inclusion in the German
Confederation; the Kingdom of Prussia also acquired some Thuringian territory and administered it within the Province of Saxony. The Thuringian duchies which
became part of the German Empire in 1871 during the Prussian-led unification of Germany were Saxe-Weimar-Eisenach, Saxe-Meiningen, Saxe-Altenburg,
Saxe-Coburg-Gotha, Schwarzburg-Sondershausen, Schwarzburg-Rudolstadt and the two principalities of Reuss Elder Line and Reuss Younger Line. In 1920, after World
War I, these small states merged into one state, called Thuringia; only Saxe-Coburg voted to join Bavaria instead. Weimar became the new capital of Thuringia.
The coat of arms of this new state was simpler than they had been previously.
</item 25>

<item 26>
Indian High Courts Act 1861
In every High Court, there is a Chief Justice and many other judges whose number is defined by the President of India.
</item 26>

<item 27>
Tejerina
Tejerina is a village situated in the north of Spain, which belongs to the León province and to the Prioro municipality, which also forms part of the Riaño
shire.
</item 27>

<item 28>
An-Nekhel Fortress
The Fortress of an-Nekhel is a Ksar (castle) located in the Nekhel Municipality of the Sinai Peninsula in Egypt. It holds a strategic location at the exact
center of the peninsula. Excavations at the site have revealed remains dating from Ancient Egypt. It has historically been an important stop and staging ground
for Muslim pilgrims undertaking the Hajj or Umra, holy Muslim pilgrimages.
</item 28>

<item 29>
Abd al-Rahman al-Tamanarti
Abu Zayd Abd al-Rahman al-Jazuli al-Tamanarti al-Mghafri (died 1070 AH, 1659/60 AD) was a qadi of the Moroccan town Taroudannt and grand qadi of the Sous area.
He is the author of " Fawaid al Jamma bi Isnadi Ouloumi al Oumma", an autobiographical work of great historical value that also includes biographies of his
instructors. Appended to this work is a chapter about dreams, "Bab al-rabi".
</item 29>

<item 30>
Tittsworth
Jesse Tittsworth (born 26 February 1979), better known under his stage name Tittsworth, is an American DJ, producer, night club owner, and record label owner.
He has worked with the likes of Q-Tip, Theophilus London, Pitbull, Kid Sister and more. He has been featured on MTV, VIBE, Pitchfork, XLR8R, and countless other
outlets.
</item 30>

<item 31>
Thomas S. Hinde
Thomas Spottswood Hinde (April 19, 1785 – February 9, 1846) was an American newspaper editor, opponent of slavery, author, historian, real estate investor,
Methodist minister and a founder of the city of Mount Carmel, Illinois. Members of the Hinde family were prominent in Virginia, Kentucky, Ohio, and Illinois.
His sons Charles T. Hinde became a shipping magnate and Edmund C. Hinde an adventurer. He was the father-in-law of judge Charles H. Constable.
</item 31>

<item 32>
Mechtilde of the Blessed Sacrament
Mechtilde of the Blessed Sacrament (birth name Catherine de Bar, 31 December 1614 – 6 April 1698), was born at Saint-Dié, Lorraine in northeastern France.
</item 32>

<item 33>
Jesse Bennett
Dr. Jesse Bennett (July 10, 1769 -- July 13, 1842) was the first American physician to perform a successful Caesarean section, which he performed on his own
wife at the birth of their only child on January 14, 1794.
</item 33>

<item 34>
Sam Ketsekile
Sam Ketsekile (born 8 May 1981) is a Mosotho footballer who currently plays as a goalkeeper for Lesotho Prison Service. He has won 15 caps for the Lesotho
national football team since 2007.
</item 34>

<item 35>
Jasti Chelameswar
Jasti Chelameswar (born 23 June 1953) was a judge of the Supreme Court of India. He retired on 22 June 2018 as the second most senior Supreme court judge.
Earlier, he was the Chief Justice of the High Court of Kerala and Gauhati High Court. He was also one of the 4 judges who held a controversial press conference
against the Chief Justice of India, Dipak Misra.
</item 35>

<item 36>
Demsa
Demsa is a Local Government Area of Adamawa State, Nigeria with headquarters located in Demsa. Demsa lies on the Benue River. Population is 180,251. It is
inhabited by ethnic groups such as the Bachama, Batta, Yandang, Bille, Mbula, Maya, Bare and fulani.
</item 36>

<item 37>
Xhelal Bey Zogu
Prince Xhelal Bey Zogu (14 May 1881 in Castle Burgajet, Ottoman Empire – 26 February 1944 in Turkey) was a son of Xhemal Pasha Zogu ( 1860–1911) and Melek Zogu
(1860–1884). As Xhemal's eldest son, Zogu was expected to be selected over his half-brother Zog of Albania to lead the family and to inherit his hereditary
responsibilities as Governor of Mati; however, for unknown reasons, he was passed over. Prince Xhelal's "Bey" title derives from the Turkish title applied to
leaders or rulers during the Ottoman Empire with variations including Beyg, Begum, Bygjymi.
</item 37>

<item 38>
São José do Mantimento
São José do Mantimento is a Brazilian municipality located in the state of Minas Gerais. The city belongs to the mesoregion of Zona da Mata and to the
microregion of Manhuaçu.
</item 38>

<item 39>
Ashur-nirari V
Ashur-nirari V was a son of Adad-nirari III, and preceded by his brother, Ashur-dan III. He inherited a difficult situation from his predecessor. The Assyrian
rulership was severely limited by the influence of court dignitaries, particularly that of Shamshi-ilu, who was the commander-in-chief (turtanu). According to
the eponym canon, for four years the king was compelled to stay "in the land." It was customary for the Assyrian king to campaign every year, and such an
indication usually meant the kingship had been seriously weakened. In his fourth and fifth regnal years, however, he campaigned to Namri (Namar). In 746 BC, a
revolt broke out again, and in the following year the throne was seized by Tiglath-Pileser III, who may have been his brother or his son, or, alternatively, a
usurper with no relationship to the previous royal house at all.
</item 39>

<item 40>
Santa Marta de Magasca
Santa Marta de Magasca is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2006 census (INE), the municipality has a
population of 252 inhabitants.
</item 40>

<item 41>
Eutaw Place Temple
Eutaw Place Temple is a large, eclectically-styled former synagogue on Eutaw Place in the Bolton Hill neighborhood of Baltimore, Maryland. The temple was
constructed to serve the German Jewish immigrant community. Originally built as a synagogue for the Temple Oheb Shalom congregation, the property was sold to
the Prince Hall Masons in 1960. It was built in 1892 as the second home of the Oheb Shalom congregation, and borrows design elements from the Great Synagogue of
Florence. The architect was Joseph Evans Sperry of Baltimore.
</item 41>

<item 42>
Joseph Seigenthaler
Joseph Seigenthaler (born 1959) is an American sculptor and video artist who was born in Nashville, Tennessee. He earned a BFA in painting from the Memphis
College of Art in 1981. Shortly after graduating, he freelanced sculpting life-sized wax figures for wax museums, primarily the Music Valley Wax Museum in
Nashville and the Country Music Wax Museum in Tamworth, Australia. He studied ceramic art at the Appalachian Center for Craft in Smithville, Tennessee between
1984 and 1986. In 1990, he received an MFA from Northern Illinois University.
</item 42>

<item 43>
Michael J. Barron
Michael J. Barron (born 1933) is the former chief judge of the Milwaukee County Circuit Court and a former member of the Wisconsin State Assembly.
</item 43>

<item 44>
Tsibritsa
The Tsibritsa (, pronounced ; also transliterated as "Cibrica", "Tzibritza"; ) is a river in the western Danubian Plain of northern Bulgaria and a right
tributary of the Danube. The river originates in the Shiroka Planina ("Wide Mountain") area of the Fore-Balkan Mountains near the Serbian border and flows in a
northeast direction diagonally through Montana Province. East of the village of Dolni Tsibar in Valchedram municipality, it flows into the Danube.
</item 44>

<item 45>
Metsweding District Municipality
Metsweding District Municipality was, from 2000 till 18 May 2011, a district municipality in Gauteng province, South Africa. Metsweding, and its component local
municipalities, was disestablished and absorbed into the Tshwane Metropolitan Municipality on the date of the 2011 municipal election.
</item 45>

<item 46>
Ndriçim Babasi
Ndriçim Babasi was a member of the Assembly of the Republic of Albania for the Democratic Party of Albania. He joined the assembly following local elections in
2011.
</item 46>

<item 47>
Chief Justice of India
Article 124 (4) of Constitution of India lays down the procedure for removal of a Judge of Supreme Court which is applicable to Chief Justice as well. Once
appointed, the Chief Justice remains in the office until the age of 65 years. He can be removed only through a process of impeachment by Parliament as follows:
</item 47>

<item 48>
Jeju (woreda)
Jeju is one of the woredas in the Oromia Region of Ethiopia. Part of the Arsi Zone, Jeju is bordered by Dodotana Sire to the west, the Misraq Shewa Zone to the
north, Merti to the east, and Sude to the south. Its administrative centre is Arboye, located 168 kilometres southeast of Addis Ababa. Other towns in this
woreda include Bolo.
</item 48>

<item 49>
Suetonius Grant Heatly
Suetonius Grant Heatly (sometimes spelled as "Heatley") (1751–1793) was a judge employed by the British East India Company and, with John Sumner, established
what is considered to be the first coal mine in India.
</item 49>

<item 50>
Dergajen
Dergajen (or "Derge Agen") is a Tigrayan tabia (municipality) located 19 kilometers east of Kwiha, Ethiopia. The administrative center of the tabia is located
in the village of Aragure. A weekly market is organized in Aragure. According to the 2007 census, 9524 people were living in the tabia, which results in a
population density of 68 inhabitants per square kilometer.
</item 50>

<item 51>
Punjab and Haryana High Court
Walia 37 Justice Raj Mohan Singh 57 Justice Jaishree Thakur 59 Justice Amit Rawal 28 Justice Deepak Sibal 36 Justice Hari Pal Verma 24 Justice Anupinder Singh
Grewal 56 Justice Dr. Shekher Dhawan 38 Justice P.B. Bajanthri 18 Justice Ramendra Jain 27 Justice Harminder Singh Madaan 65 Justice Raj Shekhar Attri 62
Justice Gurvinder Singh Gill 54 Justice Arvind Singh Sangwan 67 Justice Rajbir Sehrawat 39 Justice Anil Kshetarpal 41 Justice Avneesh Jhingan 42 Justice Mahabir
Singh Sindhu 64 Justice Sudhir Mittal 66
</item 51>

<item 52>
Liu Yin (Southern Han)
Liu Yin (劉隱) (874 – April 4, 911), formally Prince Xiang of Nanhai (南海襄王), later further posthumously honored Emperor Xiang (襄皇帝) with the temple name of
Liezong (烈宗) by his younger brother Liu Yan, was a warlord late in the Chinese dynasty Tang Dynasty and Tang's succeeding dynasty Later Liang of the Five
Dynasties and Ten Kingdoms period, who ruled Qinghai Circuit (清海, headquartered in modern Guangzhou, Guangdong) as its military governor ("Jiedushi"). It was on
the basis of his rule that Liu Yan was later able to establish the state of Southern Han.
</item 52>

<item 53>
Chief Judge of Rivers State
As of 2016, Adama Lamikanra is currently the acting Chief Judge of Rivers State. She is preceded by Daisy W. Okocha, the first woman to ever serve in that
office.
</item 53>

<item 54>
Heian period
Following Kammu's death in 806 and a succession struggle among his sons, two new offices were established in an effort to adjust the Taika-Taihō administrative
structure. Through the new Emperor's Private Office, the emperor could issue administrative edicts more directly and with more self-assurance than before. The
new Metropolitan Police Board replaced the largely ceremonial imperial guard units. While these two offices strengthened the emperor's position temporarily,
soon they and other Chinese-style structures were bypassed in the developing state. In 838 the end of the imperial-sanctioned missions to Tang China, which had
begun in 630, marked the effective end of Chinese influence. Tang China was in a state of decline, and Chinese Buddhists were severely persecuted, undermining
Japanese respect for Chinese institutions. Japan began to turn inward.
</item 54>

<item 55>
William H. Boyce
William Henry Boyce, (November 28, 1855 – February 6, 1942) was an American lawyer and politician from Georgetown, in Sussex County, Delaware, and later from
Dover, in Kent County, Delaware. He was a member of the Democratic Party, who served as Associate Justice of the Delaware Superior Court and U. S.
Representative from Delaware.
</item 55>

<item 56>
Reuss-Ebersdorf
Following the death of Count Heinrich X of Reuss-Lobenstein in 1671, Reuss-Lobenstein was ruled jointly by his three sons Heinrich III, Heinrich VIII and
Heinrich X. In 1678 Reuss-Lobenstein was partitioned with Heinrich III remaining Count of Reuss-Lobenstein, Heinrich VIII becoming Count of Reuss-Hirschberg and
Heinrich X becoming the Count of Reuss-Ebersdorf.
</item 56>

<item 57>
Elephant Butte, New Mexico
Elephant Butte is a city in Sierra County, New Mexico, United States, near Elephant Butte Reservoir and State Park. The population was 1,390 at the 2000 census.
</item 57>

<item 58>
1880 New York state election
The 1880 New York state election was held on November 2, 1880, to elect the Chief Judge of the New York Court of Appeals, as well as all members of the New York
State Assembly.
</item 58>

<item 59>
Felix Ives Batson
Born in Dickson County, Tennessee, he later moved to Clarksville, Arkansas and established a law practice. He was admitted to the bar in 1841 and was one of the
first attorneys in Johnson County. From 1853 to 1858 he was a circuit judge for the Fourth Judicial Circuit of Arkansas. In 1858 he served as a justice of the
Arkansas Supreme Court, a position he resigned in 1860. Batson as a delegate to Arkansas Secession Convention prior to the Civil War in 1861 and voted for
secession. During the American Civil War, he represented the First Congressional District of northwest Arkansas in the First Confederate Congress and the Second
Confederate Congress House of Representatives. Batson defeated well known Arkansas politician Hugh French Thomason to win election in November 1861.
</item 59>

<item 60>
Theebine railway station
Theebine railway station (formerly Kilkivan Junction) is a closed railway station on the North Coast railway line of Queensland, Australia at Theebine. Slightly
south of the railway station is the junction between the main North Coast line and the Kingaroy branch, which continues into west Queensland. It is also the
junction for the Dickabram line.
</item 60>

<item 61>
José Antunes Sobrinho
The city has a unique status in Brazil, as it is an administrative division rather than a legal municipality like other cities in Brazil. The name 'Brasília' is
commonly used as a synonym for the Federal District through synecdoche; However, the Federal District is composed of 31 administrative regions, only one of
which is Brasília proper, with a population of 209,926 in a 2011 survey; Demographic publications generally do not make this distinction and list the population
of Brasília as synonymous with the population of the Federal District, considering the whole of it as its metropolitan area. The city was one of the main host
cities of the 2014 FIFA World Cup. Additionally, Brasília hosted the 2013 FIFA Confederations Cup.
</item 61>

<item 62>
Berhale (woreda)
Berahle is one of the woredas in the Afar Region of Ethiopia. Part of the Administrative Zone 2, Berahle's territory includes part of the Afar Depression. This
woreda is bordered on the south by Afdera and Abala, on the southwest by the Tigray Region, on the west by Koneba, on the north by Dallol, and on the northeast
by Eritrea. Towns in Berahle include Berhale and Tiyarabora.
</item 62>

<item 63>
San Clemente, Chile
San Clemente is a city and commune administered by the municipality of San Clemente, located in the Talca Province of Chile's Maule Region.
</item 63>

<item 64>
Meiji (era)
The Meiji government assured the foreign powers that it would follow the old treaties negotiated by the bakufu and announced that it would act in accordance
with international law. Mutsuhito, who was to reign until 1912, selected a new reign title—Meiji, or Enlightened Rule—to mark the beginning of a new era in
Japanese history. To further dramatize the new order, the capital was relocated from Kyoto, where it had been situated since 794, to Tokyo (Eastern Capital),
the new name for Edo. In a move critical for the consolidation of the new regime, most daimyōs voluntarily surrendered their land and census records to the
Emperor in the abolition of the Han system, symbolizing that the land and people were under the Emperor's jurisdiction.
</item 64>

<item 65>
Bijuesca
Bijuesca is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 109
inhabitants.
</item 65>

<item 66>
Senica District
Senica District ("okres Senica") is a district in the Trnava Region of western Slovakia. The district is relatively rich in natural resources oil, gas, lignite.
It is industrial district, in the late period had been established here new industrial facilities. Senica District in its present borders had been established
in 1996. Administrative, cultural and economic center is its seat and largest town Senica. In Senica District is located spa Smrdáky and of cultural importance
is also basilica in Šaštín.
</item 66>

<item 67>
Eswatini
Nominations take place at the chiefdoms. On the day of nomination, the name of the nominee is raised by a show of hand and the nominee is given an opportunity
to indicate whether he or she accepts the nomination. If he or she accepts it, he or she must be supported by at least ten members of that chiefdom. The
nominations are for the position of Member of Parliament, Constituency Headman (Indvuna) and the Constituency Executive Committee (Bucopho). The minimum number
of nominees is four and the maximum is ten.
</item 67>

<item 68>
Warren Hastings
Warren Hastings (6 December 1732 – 22 August 1818), an English statesman, was the first Governor of the Presidency of Fort William (Bengal), the head of the
Supreme Council of Bengal, and thereby the first "de facto" Governor-General of India from 1774 to 1785. In 1787, he was accused of corruption and impeached,
but after a long trial, he was acquitted in 1795. He was made a Privy Counsellor in 1814.
</item 68>

<item 69>
Xexéu
Xexéu is a city in Pernambuco, Brazil. It is located in Zona da mata Pernambucana from the state capital Recife.
</item 69>

<item 70>
Adafersaw Yenadu
Adefrsew Yenadu(1873 - 1950) was an army commander, a member of the nobility of the Ethiopian Empire, and a patriot.
</item 70>

<item 71>
Cuevas de San Clemente
Cuevas de San Clemente is a municipality located in the province of Burgos, Castile and León, Spain. According to the 2004 census (INE), the municipality has a
population of 59 inhabitants.
</item 71>

<item 72>
Christophe Béchu
Christophe Béchu (born 11 June 1974 in Angers, Maine-et-Loire) is a French politician, President of the General Council of the Maine-et-Loire department since
2004 and Member of the European Parliament (MEP) elected in the 2009 European election to 2011 for the West France constituency. A former member of DL, he was a
member of the leading centre-right Union for a Popular Movement, later The Republicans, until leaving the party in early December 2017.
</item 72>

<item 73>
Sino-Tibetan relations during the Ming dynasty
The Xuande Emperor (r. 1425–1435) even granted this disciple Chosrje Shākya Yeshes the title of a "King" (王). This title does not appear to have held any
practical meaning, or to have given its holder any power, at Tsongkhapa's Ganden Monastery. Wylie notes that this—like the Karma Kargyu—cannot be seen as a
reappointment of Mongol Yuan offices, since the Gelug school was created after the fall of the Yuan dynasty.
</item 73>

<item 74>
Book of Ruth
The Book of Ruth (Hebrew: מגילת רות ‎, Megilath Ruth, ``the Scroll of Ruth '', one of the Five Megillot) is included in the third division, or the Writings
(Ketuvim), of the Hebrew Bible; in most Christian canons it is treated as a history book and placed between Judges and 1 Samuel, as it is set`` in the days when
the judges judged'', although the Syriac Christian tradition places it later, between Ecclesiastes and the Song of Songs. It is named after its central figure,
Ruth the Moabitess, the great - grandmother of David.
</item 74>

<item 75>
National Center for State Courts
The National Center for State Courts (NCSC) is a non-profit organization charged with improving judicial administration in the United States and around the
world. It functions as a think-tank, library, non-profit consulting firm for the courts, advocate for judicial and legislative reform, and a center of education
in the field of judicial administration.
</item 75>

<item 76>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 76>

<item 77>
Prote Poker
Prote Poker (born 1952) is a former Utshmau (chief) of the Mushuau Innu First Nation in the Canadian province of Newfoundland and Labrador, who served between
2007 and 2010. He was selected by the Mushuau Innu in May 2007, replacing the incumbent Utshmau Simon Pokue. He championed an alcohol ban in the community,
which was approved in 2008. He was defeated by Simeon Tshakapesh when he ran for re-election in March 2010. He and others later launched a lawsuit alleging that
the election was tainted, including the use of alcohol to buy votes. Tshakapesh denied the allegations.
</item 77>

<item 78>
Abraham Shimonaya
Mar Abraham Shimonaya (or "Shem'onaya", circa 1862–1915) was a Bishop of the Assyrian Church of the East who converted to Catholicism in 1903 and joined the
Chaldean Catholic Church. Between 1903 and his death in 1915 he was bishop of the Chaldean diocese of Hakkari.
</item 78>

<item 79>
Chief Justice of the United States
The Chief Justice of the United States is the chief judge of the Supreme Court of the United States. As such, he is head of the United States federal court
system, which functions as the judicial branch of the nation's federal government. The Chief Justice is one of nine Supreme Court justices; the other eight have
the title Associate Justice.
</item 79>

<item 80>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 80>

<item 81>
Bart Magunda Katureebe
Bart Magunda Katureebe is a Ugandan judge and the Chief Justice of Uganda. He was appointed to that position on 5 March 2015. Before that, he was a justice of
the Supreme Court of Uganda.
</item 81>

<item 82>
Herodes Atticus
Herodes Atticus (, "Hērōidēs ho Attikos"; 177), or Atticus Herodes, was a distinguished and rich Greek aristocrat and sophist who served as a Roman senator.
Appointed consul at Rome in 143, he was the first Greek to hold the rank of "consul ordinarius", as opposed to "consul suffectus". In Latin, his full name was
given as Lucius Vibullius Hipparchus Tiberius Claudius Atticus Herodes (). According to Philostratus, Herodes Atticus was a notable proponent of the Second
Sophistic. M.I. Finley described Herodes Atticus as "patron of the arts and letters (and himself a writer and scholar of importance), public benefactor on an
imperial scale, not only in Athens but elsewhere in Greece and Asia Minor, holder of many important posts, friend and kinsman of emperors."
</item 82>

<item 83>
Wife of Manoah
The wife of Manoah is an unnamed figure the Book of Judges. She is introduced in Judges 13:2 as barren woman. The angel of the Lord appears to her and tells her
she will have a son. She later gives birth to Samson.
</item 83>

<item 84>
Richard Bowie
Bowie served as chief judge of the Maryland Court of Appeals from 1861 to 1867. In 1863, he was detained by Confederate general J.E.B. Stuart near Rockville,
Maryland, but was released soon thereafter. He later served as chief judge of the sixth judicial circuit of Maryland, and as such also an associate judge of the
court of appeals of Maryland, from November 7, 1871 until his death near Rockville. He is interred in Rockville Cemetery.
</item 84>

<item 85>
Sino-Tibetan relations during the Ming dynasty
A. Tom Grunfeld says that Tsongkhapa claimed ill health in his refusal to appear at the Ming court, while Rossabi adds that Tsongkhapa cited the "length and
arduousness of the journey" to China as another reason not to make an appearance. This first request by the Ming was made in 1407, but the Ming court sent
another embassy in 1413, this one led by the eunuch Hou Xian (候顯; fl. 1403–1427), which was again refused by Tsongkhapa. Rossabi writes that Tsongkhapa did not
want to entirely alienate the Ming court, so he sent his disciple Chosrje Shākya Yeshes to Nanjing in 1414 on his behalf, and upon his arrival in 1415 the
Yongle Emperor bestowed upon him the title of "State Teacher"—the same title earlier awarded the Phagmodrupa ruler of Tibet. The Xuande Emperor (r.
</item 85>

<item 86>
Tebesa Nemine
Tebesa Nemine (born 8 February 1986 in Delta State, Nigeria) is a competitive swimmer from Nigeria and an aspiring Olympian. He is best known for winning 12
gold medals and one silver medal at the KADA 2009 Nigerian National Sports Festival in Kaduna.
</item 86>

<item 87>
Punjab and Haryana High Court
Designation Name Court No Chief Justice Krishna Murari Justice Ajay Kumar Mittal Justice Surya Kant Justice T.P.S. Mann Justice Mahesh Grover Justice Rajesh
Bindal 7 Justice M.M. Singh Bedi 8 Justice A.B. Chaudhari 9 Justice Rakesh Kumar Jain 13 Justice Jaswant Singh 14 Justice Daya Chaudhary 10 Justice Rajan Gupta
50 Justice Ajay Tewari 29 Justice Jitendra Chauhan 12 Justice Augustine George Masih 51 Justice Ritu Bahri 22 Justice Rajiv Narain Raina 25 Justice Tejinder
Singh Dhindsa 53 Justice Gurmeet Singh Sandhawalia 15 Justice Rekha Mittal 21 Justice Inderjit Singh 63 Justice Amol Rattan Singh 55 Justice Anita Chaudhry 58
Justice Fateh Deep Singh 16 Justice Jaspal Singh 23 Justice Surinder Gupta 19 Justice Sudip Ahluwalia 52 Justice Harinder Singh Sidhu 17 Justice Arun Palli 26
Justice Kuldip Singh 20 Justice Lisa Gill 61 Justice B.S.
</item 87>

<item 88>
Thomas Roe
In 1614, Roe was elected Member of Parliament for Tamworth. From 1615 to 1618, he was ambassador to the court at Agra, India, of the Great Mughal Ruler,
Jahangir. The principal object of the mission was to obtain protection for the East India Company `s factory at Surat. At the Mughal court, Roe allegedly became
a favorite of Jahangir and may have been his drinking partner. This greatly enhanced Roe's status with the Mughals. His journal was a valuable source of
information for the reign of Jahangir.
</item 88>

<item 89>
Tancredo Neves, Santa Maria
Tancredo Neves ("Tancredo Neves - Brazilian President") is a bairro in the District of Sede in the municipality of Santa Maria, in the Brazilian state of Rio
Grande do Sul. It is located in west Santa Maria.
</item 89>

<item 90>
Supreme Court of India
As per the Constitution, as held by the court in the Three Judges' Cases -- (1982, 1993, 1998), a judge is appointed to the Supreme Court by the President of
India on the recommendation of the collegium -- a closed group of the Chief Justice of India, the four most senior judges of the court and the senior-most judge
hailing from the high court of a prospective appointee. This has resulted in a Memorandum of Procedure being followed, for the appointments.
</item 90>

<item 91>
United States district court
As of 2010, there were 678 authorized district court judgeships. A study put forth by Brennan Center for Justice at New York University of Law found that under
the Obama administration and especially in the year 2009 there have been a ``uniquely high ''number of vacancies in Federal Court, averaging 60 or more from the
years 2009 to 2013. The Obama administration has blamed Senate Republicans for opposing (and therefore, not confirming) presidential nominations, while the
Republicans say Obama has been slow to nominate.
</item 91>

<item 92>
Bettié
Bettié is a town in south-eastern Ivory Coast. It is a sub-prefecture of and seat of Bettié Department in Indénié-Djuablin Region, Comoé District. Bettié is
also a commune. The town lies on the east bank of the river that forms the boundary between Comoé and Lagunes Districts.
</item 92>

<item 93>
Rosaline Bozimo
Rosaline Patricia Irorefe Bozimo (born 1 January 1946) is a Nigerian lawyer who was appointed Chief Justice of Delta State with effect from 23 March 2003. She
retired on 1 January 2011 and was succeeded by Honorable Justice Abiodun Smith.
</item 93>

<item 94>
Bartholomew Dillon
Sir Bartholomew Dillon (died 1533) was a leading Irish judge of the sixteenth century who held the offices of Chief Baron of the Irish Exchequer and Chief
Justice of the King's Bench in Ireland.
</item 94>

<item 95>
Supreme Court of India
Supreme court judges retire at the age of 65. However, there have been suggestions from the judges of the Supreme Court of India to provide for a fixed term for
the judges including the Chief Justice of India.
</item 95>

<item 96>
List of sitting judges of the Supreme Court of India
This is a list of judges of the Supreme Court of India, the highest court in the Republic of India. The list is ordered according to seniority. There are
currently 25 judges (including Chief Justice of India) against a maximum possible strength of 31. As per the Constitution of India, judges of the Supreme Court
retire at age 65.
</item 96>

<item 97>
Abubakar Ibn Umar Garba
Abubakar Ibn Umar Garbai El-Kanemi of Borno (born 1957) is the Shehu, or traditional ruler, of the Borno Emirate in northeast Nigeria.
</item 97>

<item 98>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 98>

<item 99>
Henry Bedel
Bedel was a native of Oxfordshire. One Henry Bedel took the degree of B.A. at Corpus Christi College, Oxford, on 13 February 1555-6, and M.A. 1566 (Wood, "Fasti
Oxon". (Bliss), i. 146, 172). Wood is not certain, but it seems probable from the dates, that this graduate was identical with the preacher of the same name.
Bedel was collated to the rectorship of St. Pancras, Soper Lane, on 4 October 1561, and preferred to the vicarship of Christ Church, London, on 28 January 1567.
The latter living he resigned in 1576 (Newcourt, '"Rep".' i. 320, 519). While vicar of Christ Church he preached "a sermon exhorting to pity of the poor, which
treatise may well be called the mouth of the poor". It was delivered on 15 November 1571 and published in 1573. Waterland praises it as "learned and elaborate".
This is his only extant work, although Wood says that he was the author of other sermons.
</item 99>

<item 100>
Mostyn Hanger
Sir (John) Mostyn Hanger (3 January 190811 August 1980) was a judge in the Australian state of Queensland, rising to become Chief Justice and Administrator of
the state.
</item 100>
=== END ITEM id=8eada692556c3d4f ===
