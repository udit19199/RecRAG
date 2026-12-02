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

=== ITEM id=6dda102750446216 ===
Gold sentences and facts:
Sentence 0: Yadava ( Golla )
  Fact 0.0: The text lists Golla in parentheses after Yadava.

Retrieved items:
<item 1>
Andhra Pradesh Legislative Assembly election, 2014
Prabhakar Chowdary 273 Kalyandurg Hanumatharaya Chowdari 274 Raptadu Paritala Sunitha 275 Madakasira K Eeranna 276 Hindupur Nandamuri Balakrishna 277 Penukonda
BK Partha Sarathi 278 Puttaparthi Palle Raghunatha Reddy 279 Dharmavaram Suryanarayana 280 Kadiri Chand Basha Chittoor 281 Thamballapalle G. Shankar Yadav TDP
282 Pileru Chinthala Ramachandra Reddy YSRCP 283 Madanapalle D Thippa Reddy 284 Punganur P Ramachandra Reddy 285 Chandragiri C Bhaskar Reddy 286 Tirupati
Mannuru Suguna TDP 287 Srikalahasti Bojjala Gopala Krishna Reddy 288 Satyavedu Talari Aditya 289 Nagari R.K.
</item 1>

<item 2>
Andhra Pradesh Legislative Assembly election, 2014
basha TDP 246 Kodur Srinivasulu 247 Rayachoti G. Sreekanth 248 Pulivendula YS Jaganmohan Reddy 249 Kamalapuram Raveendranath Reddy 250 Jammalamadugu Adinarayana
Reddy 251 Proddatur Rachamallu Siva Prasad Reddy 252 Mydukur Raghurami Reddy Kurnool 253 Allagadda Bhuma Akhila Priya 254 Srisailam Budda Rajaskar Reddy 255
Nandikotkur Aijayya 256 Kurnool S.V.
</item 2>

<item 3>
Andhra Pradesh Legislative Assembly election, 2014
Chiranjeevulu TDP 132 Salur Rajanna Dora YSRCP 133 Bobbili Sujay Krishna Rangarao 134 Cheepurupalli Kimidi Mrunalini TDP 135 Gajapathinagaram Kondapalli Appala
Naidu 136 Nellimarla Narayanaswamy Naidu 137 Vizianagaram Meesala Geetha 138 Srungavarapukota Lalitha Kumari Visakhapatnam 139 Bhimili Ganta Srinivasa Rao 140
Visakhapatnam East Velagapudi Ramakrishna Babu 141 Visakhapatnam South Vasupalli Ganesh Kumar 142 Visakhapatnam North P. Vishnu Kumar Raju BJP 143 Visakhapatnam
West PVGR Naidu ( Ganababu ) TDP 144 Gajuwaka Palla Srinivasarao 145 Chodavaram KSS Raju 146 Madugula Budi .
</item 3>

<item 4>
Andhra Pradesh Legislative Assembly election, 2014
) Banoth Madanlal YSRCP 116 Sathupalle ( SC ) Sandra Venkata Veeraiah TDP 117 Kothagudem Venkat Rao Jalagam TRS 118 Aswaraopeta Thati Venkateswarlu YSRCP 119
Bhadrachalam ( ST ) Sunnam Rajaiah CPM Andhra Pradesh ( edit ) Summary of MLAs elected to the Andhra Pradesh Legislative Assembly Parties and coalitions Seats
won Telugu Desam Party ( TDP ) 103 YSR Congress Party ( YSRCP ) 66 Bharatiya Janata Party ( BJP ) Independents ( IND ) Navodayam Party ( NPT ) Total 175 By
district ( edit ) ( show ) District Constituencies INC TDP YSRCP BJP Others Srikakulam 10 0 7 0 0 Vizianagaram 9 0 6 0 0 Visakhapatnam 15 0 11 0 East Godavari
19 0 12 5 West Godavari 15 0 14 0 0 Krishna 16 0 10 5
</item 4>

<item 5>
List of Telugu castes
Overseas Development Institute . p. 12 . Jump up ^ Vaugier - Chatterjee , Anne ( 2012 ) , `` Two Dominant Castes : The Socio - political System in Andhra
Pradesh '' , in Jaffrelot , Christophe ; Kumar , Sanjay , Rise of the Plebeians ? : The Changing Face of the Indian Legislative Assemblies , Routledge , p. 280
, ISBN 978 - 1 - 136 - 51662 - 7 Jump up ^ `` Central List Of Other Backward Classes '' . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=List_of_Telugu_castes&oldid=825334364 '' Categories : Indian castes Telugu society Social groups of Andhra Pradesh
Social groups of Telangana Hidden categories : Wikipedia indefinitely semi-protected pages Talk View source Contents About Wikipedia తెలుగు Edit links This page
was last edited on 12 February 2018 , at 20 : 29 . About Wikipedia
</item 5>

<item 6>
Andhra Pradesh Legislative Assembly election, 2014
Kodali Sri Venkateswara Rao YSRCP 192 Kaikalur Kamineni Srinivasa Rao BJP 193 Pedana Kagitha Venkat Rao TDP 194 Machilipatnam Kollu Ravindra 195 Avanigadda
Mandali Buddha Prasad 196 Pamarru ( SC ) Uppuleti Kalpana YSRCP 197 Penamaluru Bodepudi Prasad TDP 198 Vijayawada West Jallel Khan TDP 199 Vijayawada Central
Bonda Umamaheswara Rao TDP 200 Vijayawada East Gadde Ramamohan 201 Mylavaram Devineni Uma Maheswara Rao 202 Nandigama ( SC ) Thangirala Sowmya 203 Jaggayyapeta
Sreeram Rajagopal ( Tataiah ) Guntur 204 Pedakurapadu Sridhar 205 Tadikonda ( SC ) Tenali Sravana Kumar 206 Mangalagiri Aalla Ramakrishna Reddy YSRCP 207
Ponnuru Dhulipalla Narendra Kumar
</item 6>

<item 7>
Andhra Pradesh Legislative Assembly election, 2014
Ramakrishna Reddy YSRCP 207 Ponnuru Dhulipalla Narendra Kumar TDP 208 Vemuru ( SC ) Ananda Babu Nakka 209 Repalle Anagani Satya Prasad 210 Tenali Rajendra
Prasad Alapati 211 Bapatla Kona RAghupati YSRCP 212 Prathipadu ( SC ) Ravella Kishore Babu TDP 213 Guntur West Venu Gopala Reddy 214 Guntur East Musthafa Shaik
YSRCP 215 Chilakaluripet Prathipati Pulla Rao TDP 216 Narasaraopet Gopireddy Srinivas Reddy YSRCP 217 Sattenapalle Kodela Siva Prasad Rao TDP 218 Vinukonda GVS
Anjaneyulu 219 Gurajala Yarapathneni Srinivasa Rao 220 Macherla Pinneli Ramakrishna Reddy YSRCP Prakasam 221 Yerragondapalem ( SC ) P David raju 222 Darsi
Shiddha Raghava
</item 7>

<item 8>
List of Telugu castes
Mutrasi Tenugollu Munnurukapu ( Telangana ) Nagavasam ( Nagavamsa ) Neeli ( Nelli ) Pollinativelama ( of Srikakulam & Visakhapatnam Districts ) Poosala Passi
Rangarez or Bhavasara Kshatriya Sadhuchetty Satani ( Chattadasrivaishnava , Chatadi ) Tammali Turupu Kapu and Gajula Kapu of Srikakulam , Vizianagram &
Visakhapatnam Districts who are subject to social customs of divorce & remarriages among their women Uppara or Sagara Vanjara ( Vanjari ) Yadava ( Golla ) Pala
- Ekari Ayyaraka Nagaralu Pondara Lodh , Lodha , Lodhi Kurakula Kasi kapadi Gajula Balija ( who are traditionally associated with selling of Bangles ) Vannia
Vanniar Vannikula - Kshatriya Sarollu Atirasa ( of Polavaram , Gopalapuram , Koyyalagudem , Buttayagudem ,
</item 8>

<item 9>
List of Telugu castes
List of telugu castes - wikipedia List of telugu castes Jump to : navigation , search Telugu society is nowadays officially classified into a number of groups ,
some of which align with the concept of caste . Contents ( hide ) 1 Forward Classes 2 Backward Classes 3 See also 4 References Forward Classes Forward castes do
not qualify for government reservations . Those present in Andhra Pradesh are : Brahmin Kamma Kapu Komati Kshatriya Reddy Velama Some communities within these
groups are instead classified under other categories , as noted below . Backward Classes Some communities are classified as Other Backward Classes due to social
, financial , educational , and / or political discrimination . Agnikulakshatriya Palli Vadabalija Bestha Jalari Gangavar Gangaputra Goondla Vanyakulakshtriya
Vannekapu Vannereddi Pallikapu Pallireddi Nayyala Pattapu Balasanthu , Bahurupi Bandara Budabukkala Rajaka , Chakali ,
</item 9>

<item 10>
Andhra Pradesh Legislative Assembly election, 2014
Palakollu Nimmala Rama Naidu 177 Narasapuram Bandaru Madhava Naidu 178 Bhimavaram Pulaparthy Ramanjaneyulu 179 Undi Vetukuri Shivaramaraju 180 Tanuku Arimilli
Radhakrishna 181 Tadepalligudem P Manikyala Rao BJP 182 Unguturu Ganni Veeranjaneyulu TDP 183 Denduluru Chintamaneni Prabhakar 184 Eluru Badeti Bujji 185
Gopalapuram ( SC ) Muppidi Venkateshwara Rao 186 Polavaram ( ST ) Modiyam Srinivasa Rao 187 Chintalapudi ( SC ) Peethala Sujatha Krishna 188 Tiruvuru ( SC )
Kokkilagadda Rakshana Nidhi YSRCP 189 Nuzvid Meka Pratap Apparao 190 Gannavaram Vallabhaneni Vamsimohan TDP 191 Gudivada Kodali Sri Venkateswara Rao YSRCP 192
Kaikalur Kamineni
</item 10>

<item 11>
Andhra Pradesh Legislative Assembly election, 2014
Mutyala Naidu YSRCP 147 Araku Valley Kidari Sarveswara Rao 148 Paderu Giddi Eswari 149 Anakapalle Peela Govinda Satyanarayana TDP 150 Pendurthi Bandaru
Sathyanarayana Murthy 151 Yelamanchili Panchakarla Ramesh Babu 152 Payakaraopet Vangalapudi Anitha 153 Narsipatnam Ch . Ayyannapatrudu East Godavari 154 Tuni
Dadishetty Raja YSRCP 155 Prathipadu Varapula Subbarao 156 Pithapuram SVSN Varma IND 157 Kakinada Rural Pilli Ananthalakshmi TDP 158 Peddapuram Nimmakayala
chinna Rajappa 159 Anaparthy Nallamilli Rama Krishna Reddy 160 Kakinada City Vanamadi Venkateswararao 161 Ramachandrapuram Thota Thrimurthulu 162 Mummidivaram
Daatla Subbaraju (
</item 11>

<item 12>
List of Telugu castes
Gopalapuram , Koyyalagudem , Buttayagudem , Chagallu Mandals of West Godavari Distt. and Devipattanam , Korukonda and Gokavaram Mandals of East Godavari
District ) Patra Sikligar Siddula Gudia / Gudiya ( confined to Srikakulam , Vizianagaram and Visakhapatnam Districts only ) Kurmi ( confined to Telangana Region
and also Krishna District only ) Budubunjala / Bhunjwa / Bhadbhunja ( confined to Hyderabad and Ranga Reddy Districts only ) Lakkamari Kapu ( confined to
Telangana Region only ) See also Scheduled Castes and Scheduled Tribes List of Scheduled Tribes in India # Andhra Pradesh References Jump up ^ Srinivasulu , K.
`` Caste , Class and Social Articulation in Andhra Pradesh : Mapping Differential Regional Trajectories '' ( PDF ) . Overseas Development Institute . p. 12 .
</item 12>

<item 13>
List of Telugu castes
Buragana Kalinga , Buragam Kalinga , Pandiri Kalinga , Kalinga Kepmare or Reddika Mondepatta Mondipatta Nokkar Pariki Muggula Yata Chopemari Kaikadi
Joshinandiwala Odde Oddilu Vaddi Vaddelu Mandula Mehtar ( Muslim ) Kunapuli Achukatlavandlu Aryakshatriya , Chittari , Giniyar , Chitrakara , Nakhas Devanga
Ediga Gowda ( Gamalla , Kalalee ) Goundla Settibalija ( of Visakhapatnam , East Godavari , West Godavari and Krishna District ) Dudekula , Laddaf , Pinjari or
Noorbash Gandla , Telikula , Devathilakula Jandra Kummara or Kulala or Salivahana Karikalabhakthulu Kaikolan or Kaikola ( Sengundam or Sengunther )
Karnabhakthulu Kuruba or Kuruma Nagavaddilu Neelakanthi Patkar ( Khatri ) Perika ( Perike Balija ,
</item 13>

<item 14>
List of Telugu castes
Bahurupi Bandara Budabukkala Rajaka , Chakali , Vannar Dasari ( formerly engaged in Bhikshatana ) Dommara Gangiredlavaru Jangam whose traditional occupation is
begging Jogi Katipapala Korcha , Koracha Medari or Mahendra Mondivaru Mondibanda Banda Nayi - Brahmin ( Mangali , Mangala , Bhajanthri ) Vamsha Raj Pamula
Pardhi ( Mirshikari , Nirshikari ) Pambala Peddammavandlu , Devaravandlu , Yellammavandlu , Mutyalammavandlu Veeramushti ( Neetikotala ) , Veerabhadreeya
Valmiki Boya ( Boya Bedar , Kirataka Nishadi , Yellappi , Yellapu / Yellapondlu , Pedda Boya ) Talayari , Chunduvallu Gudala Kanjara - Bhatta Kinthala Kalinga ,
Buragana Kalinga , Buragam Kalinga , Pandiri Kalinga ,
</item 14>

<item 15>
Andhra Pradesh Legislative Assembly election, 2014
K. Roja salvamani YSRCP 290 Gangadhara Nellore ( SC ) Narayana Swamy 291 Chittoor Sathya Prabha TDP 292 Puthalapattu Sunil Kumar YSRCP 293 Palamaner Amaranath
Reddy 294 Kuppam N. Chandrababu Naidu TDP See also ( edit ) State Assembly elections in India , 2014 List of constituencies of the Assembly of Andhra Pradesh
2014 Andhra Pradesh General Election External links ( edit ) Chief Election Officer 's website for General Elections 2014 Elections commission -- 2014 AP
Assembly election results Elections commission -- 2014 Parliament elections results References ( edit ) Jump up ^ Staff Reporter . `` KCR to contest from Gajwel
'' . The Hindu . Jump up ^ Special Correspondent . `` Jagan to contest from Pulivendula '' . The Hindu . Jump up ^ `` Ponnala Lakshmaiah is Telangana Pradesh
Congress Committee chief , Raghuveera APCC president '' . The Times of India .
</item 15>

<item 16>
Andhra Pradesh Legislative Assembly election, 2014
( SC ) P David raju 222 Darsi Shiddha Raghava Rao TDP 223 Parchur Y SAMBHA SIVA 224 Addanki G Ravi Kumar YSRCP 225 Chirala A Krishnamohan NP 226
Santhanuthalapadu ( SC ) Adimulapau Suresh YSRCP 227 Ongole Damacharla Janardhana Rao TDP 228 Kandukur Pothula Ramarao YSRCP 229 Kondapi ( SC ) DBV Swamy TDP
230 Markapuram Janke Venkata Reddy YSRCP 231 Giddalur Muttumula Ashok Reddy 232 Kanigiri Kadiri Babu rao TDP Nellore 233 Kavali PRATHAP KUMAR REDDY YSRCP 234
Atmakur Mekapati Gautam Reddy 235 Kovur Polamreddy srinivasulu reddy TDP 236 Nellore City P Anil Kumar Yadav YSRCP 237 Nellore Rural K Srihar Reddy 238
Sarvepalli Kakani
</item 16>

<item 17>
Andhra Pradesh Legislative Assembly election, 2014
237 Nellore Rural K Srihar Reddy 238 Sarvepalli Kakani Govardhan Reddy 239 Gudur Pasham Sunil Kumar 240 Sullurpeta Kiliveti Sanjeevaiah 241 Venkatagiri
Kurugondla Ramakrishna TDP 242 Udayagiri Bollineni Ramarao Kadapa 243 Badvel Jayaramulu TDP 244 Rajampet Mallikarjuna Reddy TDP 245 Kadapa Amjad basha TDP 246
Kodur Srinivasulu 247 Rayachoti G.
</item 17>

<item 18>
Andhra Pradesh Legislative Assembly election, 2014
V. Mohan Reddy 257 Panyam Gowru Charitha Reddy 258 Nandyal Bhooma Brahma Nanda Reddy TDP 259 Banaganapalle BC Janardhan Reddy 260 Dhone Buggana RajaReddy YSRCP
261 Pattikonda Kambalapadu Ediga Krishna Murthy TDP 262 Kodumur Mani Gandhi YSRCP 263 Yemmiganur Jayanageswar Reddy TDP 264 Mantralayam Y . Balanagi Reddy YSRCP
265 Adoni Y . Sai Prasad Reddy 266 Alur Gummanuri Jayaramulu Anantapur 267 Rayadurg K. Srinivasulu TDP 268 Uravakonda Vishweshwar Reddy YSRCP 269 Guntakal
Jitendra Goud TDP 270 Tadpatri JC Prabhakar Reddy 271 Singanamala Yamini Bala 272 Anantapur Urban V.
</item 18>

<item 19>
List of Telugu castes
Puragiri Kshatriya ) Nessi or Kurni Padmasali ( Sali , Saliyan , Pattusali , Senapathulu , Thogata Sali ) Srisayana ( Segidi ) Swakulasali Thogata , Thogati or
Thogata Veerakshatriya Viswabrahmin or Viswakarma ( Ausula or Kamsali , Kammari , Kanchari , Vadla or Vadra or Vadrangi and Silpi ) Scheduled Castes converts to
Christianity and their progeny Agaru Arekatika , Katika , Quresh ( Muslim Butchers ) Atagara Bhataraju Chippolu ( Mera ) Gavara Godaba Hatkar Jakkala Jingar
Kandra Koshti Kachi Surya Balija ( Kalavanthula ) , Ganika Krishnabhalija ( Dasari , Bukka , Bukka Ayavar ) Koppulavelama Mathura Mali ( where they are not
Scheduled Tribe ) Mudiraj ,
</item 19>

<item 20>
Andhra Pradesh Legislative Assembly election, 2014
Thota Thrimurthulu 162 Mummidivaram Daatla Subbaraju ( Buchibabu ) 163 Amalapuram Ayithabathula Ananda Rao 164 Razole Gollapalli Surya Rao 165 Gannavaram
Pulaparthy Narayana Murthy 166 Kothapeta Chirla Jaggi Reddy YSRCP 167 Mandapeta Vegulla Jogeshwara Rao TDP 168 Rajanagaram Pendhurthi Venkatesh 169 Rajahmundry
City Aakula Sathyanarayana BJP 170 Rajahmundry Rural Gorantla Buchhaiah Chowdary TDP 171 Jaggampeta Jyothula Venkata Apparao TDP 172 Rampachodavaram Vanthala
Rajeshwari West Godavari 173 Kovvur Kothapalli Samuel Jawahar TDP 174 Nidadavole Burugupalli Shesha Rao 175 Achanta Pitani Sathyanarayana 176 Palakollu Nimmala
Rama Naidu 177 Narasapuram Bandaru
</item 20>
=== END ITEM id=6dda102750446216 ===

=== ITEM id=f5cf98682dd982a7 ===
Gold sentences and facts:
Sentence 0: Drawing is one of the major forms of expression within the visual arts . It is generally concerned with the marking of lines and areas of tone onto paper / other material , where the accurate representation of the visual world is expressed upon a plane surface . Traditional drawings were monochrome , or at least had little colour , while modern colored - pencil drawings may approach or cross a boundary between drawing and painting . In Western terminology , drawing is distinct from painting , even though similar media often are employed in both tasks . Dry media , normally associated with drawing , such as chalk , may be used in pastel paintings . Drawing may be done with a liquid medium , applied with brushes or pens . Similar supports likewise can serve both : painting generally involves the application of liquid paint onto prepared canvas or panels , but sometimes an underdrawing is drawn first on that same support .
  Fact 0.0: Drawing is one of the major forms of expression within the visual arts.
  Fact 0.1: Drawing is generally concerned with the marking of lines and areas of tone onto paper or other material.
  Fact 0.2: In drawing, the accurate representation of the visual world is expressed upon a plane surface.
  Fact 0.3: Traditional drawings were monochrome, or at least had little colour.
  Fact 0.4: Modern colored-pencil drawings may approach or cross a boundary between drawing and painting.
  Fact 0.5: In Western terminology, drawing is distinct from painting.
  Fact 0.6: Drawing and painting can employ similar media even though they are distinct tasks.
  Fact 0.7: Dry media normally associated with drawing, such as chalk, may be used in pastel paintings.
  Fact 0.8: Drawing may be done with a liquid medium applied with brushes or pens.
  Fact 0.9: Similar supports can serve both drawing and painting.
  Fact 0.10: Painting generally involves the application of liquid paint onto prepared canvas or panels.
  Fact 0.11: Sometimes an underdrawing is drawn first on the same support that is later painted.

Retrieved items:
<item 1>
Drawing
These drawings , known as pictograms , depicted objects and abstract concepts . The sketches and paintings produced by Neolithic times were eventually stylised
and simplified in to symbol systems ( proto - writing ) and eventually into early writing systems . Drawing in manuscripts ( edit ) Before the widespread
availability of paper , 12th - century monks in European monasteries used intricate drawings to prepare illustrated , illuminated manuscripts on vellum and
parchment . Drawing has also been used extensively in the field of science , as a method of discovery , understanding and explanation . Drawing in science (
edit ) In 1616 , astronomer Galileo Galilei explained the changing phases of the moon through his observational telescopic drawings . In 1924 , geophysicist
Alfred Wegener used illustrations to visually demonstrate the origin of the continents . Drawing as artistic expression ( edit ) Drawing is used to express one
's creativity , and therefore has been prominent in the world of art . Throughout much of history , drawing was regarded as the foundation for artistic practice
. Initially , artists used and reused wooden tablets for the production of their drawings . Following the widespread availability of paper in the 14th century ,
the use of drawing in the arts increased .
</item 1>

<item 2>
Drawing
Jump up ^ Ruskin , John ( 1857 ) . The Elements of Drawing . Mineola , NY : Dover Publishcations Inc . Jump up ^ McManus , I.C. ; Chamberlain , R.S. ; Loo , P.
- K. ; Rankin , Q. ; Riley , H. ; Brunswick , N. ( 2010 ) . `` Art students who can not draw : exploring the relations between drawing ability , visual memory ,
accuracy of copying , and dyslexia '' ( PDF ) . Psychology of Aesthetics , Creativity and the Arts . 4 : 18 -- 30 . doi : 10.1037 / a0017335 . Jump up ^ Fayena
- Tawil , F. ; Kozbelt , A. ; Sitaras , S. ( 2011 ) . `` Think global , act local : A protocol analysis comparison of artists ' and nonartists ' cognitions ,
metacognitions , and evaluations while drawing '' . Psychology of Aesthetics , Creativity and the Arts . 5 : 135 -- 45 .
</item 2>

<item 3>
Drawing
World - renowned artists such as Pablo Picasso , Andy Warhol and Jean - Michel Basquiat helped challenge the status quo , with drawing being very much at the
centre of their practice , and often re-interpreting traditional technique . Basquiat 's drawings were produced in many different mediums , most commonly ink ,
pencil , felt - tip or marker , and oil - stick , and he drew on any surface that came to hand , such as doors , clothing , refrigerators , walls and baseball
helmets . Modern - day artists such as Tracey Emin observe the legacy and importance of drawing , engraving and print making techniques in their vast array ,
passed down through millennia .
</item 3>

<item 4>
Drawing
The centuries have produced a canon of notable artists and draftsmen , each with their own distinct language of drawing , including : 14th , 15th and 16th :
Leonardo da Vinci Albrecht Dürer Hans Holbein the Younger Michelangelo Pisanello Raphael 17th : Claude Jacques de Gheyn II Guercino Nicolas Poussin Rembrandt
Peter Paul Rubens Pieter Saenredam 18th : François Boucher Jean - Honoré Fragonard Giovanni Battista Tiepolo Antoine Watteau 19th : Aubrey Beardsley Paul
Cézanne Jacques - Louis David Honoré Daumier Edgar Degas Théodore Géricault Francisco Goya Jean - Auguste - Dominique Ingres Pierre - Paul Prud'hon Odilon Redon
John Ruskin Georges Seurat Henri de Toulouse - Lautrec Vincent van Gogh 20th : Max Beckmann Jean Dubuffet M.C.
</item 4>

<item 5>
Drawing
`` Visualizing thought '' . Topics in Cognitive Science . 3 ( 3 ) : 499 -- 535 . doi : 10.1111 / j. 1756 - 8765.2010. 01113. x . Jump up ^ Farthing , S ( 2011 )
. `` The Bigger Picture of Drawing '' ( PDF ) . Jump up ^ http://ttd2011.pressible.org/files/2012/05/Thinking-through-Drawing_Practice-into-Knowledge.pdf Jump
up ^ Robinson , A ( 2009 ) . Writing and script : a very short introduction . New York : Oxford University Press . ^ Jump up to : Kovats , T ( 2005 ) . The
Drawing Book . London : Black Dog Publishing . Jump up ^ Walker , J. F ; Duff , L ; Davies , J ( 2005 ) . `` Old Manuals and New Pencils '' . Drawing - The
Process . Bristol : Intellect Books . Jump up ^ See the discussion on erasable drawing boards and ' tafeletten ' in van de Wetering , Ernst .
</item 5>

<item 6>
Drawing
Sometimes the artist leaves a section of the image untouched while filling in the remainder . The shape of the area to preserve can be painted with masking
fluid or cut out of a frisket and applied to the drawing surface , protecting the surface from stray marks until the mask is removed . Another method to
preserve a section of the image is to apply a spray - on fixative to the surface . This holds loose material more firmly to the sheet and prevents it from
smearing . However the fixative spray typically uses chemicals that can harm the respiratory system , so it should be employed in a well - ventilated area such
as outdoors . Another technique is subtractive drawing in which the drawing surface is covered with graphite or charcoal and then erased to make the image .
Tone ( edit ) A pencil drawing with hatching and shading Shading is the technique of varying the tonal values on the paper to represent the shade of the
material as well as the placement of the shadows . Careful attention to reflected light , shadows and highlights can result in a very realistic rendition of the
image . Blending uses an implement to soften or spread the original drawing strokes .
</item 6>

<item 7>
Drawing
5 : 135 -- 45 . doi : 10.1037 / a0021019 . Jump up ^ White , Susan D. ( 2006 ) . Draw Like da Vinci . London : Cassell Illustrated , pp. 42 -- 61 . ISBN
9781844034444 . Further reading Edwards , Betty . The New Drawing on the Right Side of the Brain , HarperCollins Publishers Ltd ; 3Rev Ed edition , 2001 , ISBN
978 - 0 - 00 - 711645 - 4 Brommer , Gerald F. Exploring Drawing . Worcester , Massachusetts : Davis Publications . 1988 . Bodley Gallery , New York , N.Y. ,
Modern master drawings , 1971 , OCLC 37498294 . Holcomb , M. ( 2009 ) . Pen and Parchment : Drawing in the Middle Ages . New York : The Metropolitan Museum of
Art . Hillberry , J.D. Drawing Realistic Textures in Pencil , North Light Books , 1999 , ISBN 0 - 89134 - 868 - 9 .
</item 7>

<item 8>
Drawing
Drawing - wikipedia Drawing Jump to : navigation , search For other uses , see Drawing ( disambiguation ) . Pen and wash lion by Rembrandt in the Louvre Drawing
is a form of visual art in which a person uses various drawing instruments to mark paper or another two - dimensional medium . Instruments include graphite
pencils , pen and ink , inked brushes , wax colored pencils , crayons , charcoal , chalk , pastels , various kinds of erasers , markers , styluses , various
metals ( such as silverpoint ) and electronic drawing . A drawing instrument releases a small amount of material onto a surface , leaving a visible mark . The
most common support for drawing is paper , although other materials , such as cardboard , plastic , leather , canvas , and board , may be used . Temporary
drawings may be made on a blackboard or whiteboard or indeed almost anything . The medium has been a popular and fundamental means of public expression
throughout human history . It is one of the simplest and most efficient means of communicating visual ideas . The wide availability of drawing instruments makes
drawing one of the most common artistic activities .
</item 8>

<item 9>
Drawing
3.609 . Jump up ^ van Somers , P ( 1989 ) . `` A system for drawing and drawing - related neuropsychology '' . Cognitive Neuropsychology. 6 : 117 -- 64 . doi :
10.1080 / 02643298908253416 . Jump up ^ Cohen , D.J. ; Jones , H.E. ( 2008 ) . and jones - aca - 2 - 1 - 8. pdf `` How shape constanct related to drawing
accuracy '' Check url = value ( help ) ( PDF ) . The Psychology of Aesthetics , Creativity and the Arts . 2 ( 1 ) : 8 -- 19 . doi : 10.1037 / 1931 - 3896.2. 1.8
. Jump up ^ Edwards , B ( 1989 ) . Drawing on the Right Side of the Brain . New York , NY : Putnam . ISBN 978 - 1585429202 . Jump up ^ Ruskin , John ( 1857 ) .
The Elements of Drawing .
</item 9>

<item 10>
Drawing
Traditional drawings were monochrome , or at least had little colour , while modern colored - pencil drawings may approach or cross a boundary between drawing
and painting . In Western terminology , drawing is distinct from painting , even though similar media often are employed in both tasks . Dry media , normally
associated with drawing , such as chalk , may be used in pastel paintings . Drawing may be done with a liquid medium , applied with brushes or pens . Similar
supports likewise can serve both : painting generally involves the application of liquid paint onto prepared canvas or panels , but sometimes an underdrawing is
drawn first on that same support . Drawing is often exploratory , with considerable emphasis on observation , problem - solving and composition . Drawing is
also regularly used in preparation for a painting , further obfuscating their distinction . Drawings created for these purposes are called studies Madame
Palmyre with Her Dog , 1897 . Henri de Toulouse - Lautrec There are several categories of drawing , including figure drawing , cartooning , doodling , and free
hand .
</item 10>

<item 11>
Drawing
Once these basic volumes have been assembled into a likeness , then the drawing can be refined into a more accurate and polished form . The lines of the
primitive volumes are removed and replaced by the final likeness . Drawing the underlying construction is a fundamental skill for representational art , and is
taught in many books and schools . Its correct application resolves most uncertainties about smaller details , and makes the final image look consistent . A
more refined art of figure drawing relies upon the artist possessing a deep understanding of anatomy and the human proportions . A trained artist is familiar
with the skeleton structure , joint location , muscle placement , tendon movement , and how the different parts work together during movement . This allows the
artist to render more natural poses that do not appear artificially stiff . The artist is also familiar with how the proportions vary depending on the age of
the subject , particularly when drawing a portrait . Two - point perspective drawing Perspective ( edit ) Linear perspective is a method of portraying objects
on a flat surface so that the dimensions shrink with distance . Each set of parallel , straight edges of any object , whether a building or a table , follows
lines that eventually converge at a vanishing point .
</item 11>

<item 12>
Drawing
Investigative studies have aimed to explain the reasons why some individuals draw better than others . One study posited four key abilities in the drawing
process : perception of objects being drawn , ability to make good representational decisions , motor skills required for mark - making and the drawer 's own
perception of their drawing . Following this hypothesis , several studies have sought to conclude which of these processes are most significant in affecting the
accuracy of drawings . Drawing process in the Academic Study of a Male Torso by Jean - Auguste - Dominique Ingres ( 1801 , National Museum , Warsaw ) Motor
control Motor control is an important physical component in the ' Production Phase ' of the drawing process . It has been suggested that motor control plays a
role in drawing ability , though its effects are not significant . Perception It has been suggested that an individual 's ability to perceive an object they are
drawing is the most important stage in the drawing process . This suggestion is supported by the discovery of a robust relationship between perception and
drawing ability . This evidence acted as the basis of Betty Edwards ' how - to drawing book , Drawing on the Right Side of the Brain .
</item 12>

<item 13>
Drawing
Landa , Robin . Take a line for a walk : A Creativity Journal . Boston : Wadsworth , 2011 . ISBN 978 - 1 - 111 - 83922 - 2 Lohan , Frank . Pen & Ink Techniques
, Contemporary Books , 1978 , ISBN 0 - 8092 - 7438 - 8 . Ruskin , J. ( 1857 ) . The Elements of Drawing . Mineola , NY : Dover Publications Inc . ISBN 978 - 1 -
453 - 84264 - 5 Spears , Heather . The Creative Eye . London : Arcturus. 2007 . ISBN 978 - 0 - 572 - 03315 - 6 . World Book , Inc . The World Book Encyclopedia
Volume 5 , 1988 , ISBN 0 - 7166 - 0089 - 7 . Drawing / Thinking : Confronting an Electronic Age , edited by Marc Treib , 2008 , ISBN 0 - 415 - 77560 - 4
External links ( edit ) Wikimedia Commons has media related to Drawing .
</item 13>

<item 14>
Drawing
The wide availability of drawing instruments makes drawing one of the most common artistic activities . In addition to its more artistic forms , drawing is
frequently used in commercial illustration , animation , architecture , engineering and technical drawing . A quick , freehand drawing , usually not intended as
a finished work , is sometimes called a sketch . An artist who practices or works in technical drawing may be called a drafter , draftsman or a draughtsman .
Contents ( hide ) 1 Overview 2 History 2.1 Drawing in communication 2.2 Drawing in manuscripts 2.3 Drawing in science 2.4 Drawing as artistic expression 3
Notable artists and draftsmen 4 Materials 5 Technique 6 Tone 7 Form and proportion 8 Perspective 9 Artistry 10 Process 11 Seven Ps of drawing 12 See also 13
References 14 External links Overview ( edit ) Galileo Galilei . Phases of the Moon . 1616 . Drawing is one of the major forms of expression within the visual
arts . It is generally concerned with the marking of lines and areas of tone onto paper / other material , where the accurate representation of the visual world
is expressed upon a plane surface .
</item 14>

<item 15>
Drawing
There are also many drawing methods , such as line drawing , stippling , shading , the surrealist method of entopic graphomania ( in which dots are made at the
sites of impurities in a blank sheet of paper , and lines are then made between the dots ) , and tracing ( drawing on a translucent paper , such as tracing
paper , around the outline of preexisting shapes that show through the paper ) . A quick , unrefined drawing may be called a sketch . In fields outside art ,
technical drawings or plans of buildings , machinery , circuitry and other things are often called `` drawings '' even when they have been transferred to
another medium by printing . History ( edit ) Drawing in communication ( edit ) Drawing is one of the oldest forms of human expression , with evidence for its
existence preceding that of written communication . It is believed that drawing was used as a specialised form of communication before the invention of the
written language , demonstrated by the production of cave and rock paintings around 30,000 years ago ( Art of the Upper Paleolithic ) . These drawings , known
as pictograms , depicted objects and abstract concepts .
</item 15>

<item 16>
Drawing
This reproduces the effect of atmospheric haze , and cause the eye to focus primarily on objects drawn in the foreground . Chiaroscuro study drawing by William
- Adolphe Bouguereau Artistry ( edit ) The composition of the image is an important element in producing an interesting work of artistic merit . The artist
plans element placement in the art to communicate ideas and feelings with the viewer . The composition can determine the focus of the art , and result in a
harmonious whole that is aesthetically appealing and stimulating . The illumination of the subject is also a key element in creating an artistic piece , and the
interplay of light and shadow is a valuable method in the artist 's toolbox . The placement of the light sources can make a considerable difference in the type
of message that is being presented . Multiple light sources can wash out any wrinkles in a person 's face , for instance , and give a more youthful appearance .
In contrast , a single light source , such as harsh daylight , can serve to highlight any texture or interesting features . When drawing an object or figure ,
the skilled artist pays attention to both the area within the silhouette and what lies outside .
</item 16>

<item 17>
Drawing
At this point , drawing was commonly used as a tool for thought and investigation , acting as a study medium whilst artists were preparing for their final
pieces of work . The Renaissance brought about a great sophistication in drawing techniques , enabling artists to represent things more realistically than
before , and revealing an interest in geometry and philosophy . The invention of the first widely available form of photography led to a shift in the hierarchy
of the arts . Photography offered an alternative to drawing as a method for accurately representing visual phenomena , and traditional drawing practice was
given less emphasis as an essential skill for artists , particularly so in Western society . Example of a typical drawing by American artist and notable
draftsman , Jean - Michel Basquiat , Untitled ( Axe / Rene ) 1982 . Basquiat produced over 1500 drawings and pushed the boundaries of drawing in the late 20th -
century Notable artists and draftsmen ( edit ) Drawing became significant as an art form around the late 15th century , with artists and master engravers such
as Albrecht Dürer and Martin Schongauer ( c. 1448 - 1491 ) , the very first Northern engraver known by name .
</item 17>

<item 18>
Drawing
Pen and ink drawings often use hatching -- groups of parallel lines . Cross-hatching uses hatching in two or more different directions to create a darker tone .
Broken hatching , or lines with intermittent breaks , form lighter tones -- and controlling the density of the breaks achieves a gradation of tone . Stippling
uses dots to produce tone , texture and shade . Different textures can be achieved depending on the method used to build tone . Drawings in dry media often use
similar techniques , though pencils and drawing sticks can achieve continuous variations in tone . Typically a drawing is filled in based on which hand the
artist favors . A right - handed artist draws from left to right to avoid smearing the image . Erasers can remove unwanted lines , lighten tones , and clean up
stray marks . In a sketch or outline drawing , lines drawn often follow the contour of the subject , creating depth by looking like shadows cast from a light in
the artist 's position . Sometimes the artist leaves a section of the image untouched while filling in the remainder .
</item 18>

<item 19>
Drawing
Look up drawing in Wiktionary , the free dictionary . Wikiversity has learning resources about Drawing Timeline of Drawing Development in Children On Drawing ,
an essay about the craft of drawing , by artist Norman Nason . Archived from the original on April 25 , 2012 . Art - Drawing http://www.drawingforall.net/
Drawing lessons Drawing Resources Line and Form ( 1900 ) by Walter Crane at Project Gutenberg Leonardo da Vinci : anatomical drawings from the Royal Library ,
Windsor Castle , exhibition catalog fully online as PDF from The Metropolitan Museum of Art ( a great drawing resource ) . Leonardo da Vinci , Master Draftsman
, exhibition catalog fully online as PDF from The Metropolitan Museum of Art ( a great drawing resource ) . Drawing in the Middle Ages A summary of how drawing
was used as part of the artistic process in the Middle Ages . ( hide ) Visual arts Architecture Art Ceramics Craft Drawing Design Painting Photography Public
art Sculpture Site - specific art Street art Computer art Filmmaking Printmaking List of artistic media GND : 4127900 - 1 NDL : 00561487 Retrieved from ``
https://en.wikipedia.org/w/index.
</item 19>

<item 20>
Drawing
Escher Arshile Gorky George Grosz Paul Klee Oscar Kokoschka Käthe Kollwitz Alfred Kubin André Masson Alphonse Mucha Jules Pascin Pablo Picasso Egon Schiele Jean
- Michel Basquiat Andy Warhol Frank Auerbach 21st : Tracey Emin Banksy Materials ( edit ) The medium is the means by which ink , pigment or color are delivered
onto the drawing surface . Most drawing media are either dry ( e.g. graphite , charcoal , pastels , Conté , silverpoint ) , or use a fluid solvent or carrier (
marker , pen and ink ) . Watercolor pencils can be used dry like ordinary pencils , then moistened with a wet brush to get various painterly effects . Very
rarely , artists have drawn with ( usually decoded ) invisible ink . Metalpoint drawing usually employs either of two metals : silver or lead . More rarely used
are gold , platinum , copper , brass , bronze , and tinpoint . Paper comes in a variety of different sizes and qualities , ranging from newspaper grade up to
high quality and relatively expensive paper sold as individual sheets .
</item 20>
=== END ITEM id=f5cf98682dd982a7 ===

=== ITEM id=bc14bb64da92843c ===
Gold sentences and facts:
Sentence 0: The Doris Bither case, also known as the Entity hauntings, was an alleged haunting which occurred in 1974 at Culver City, California where a woman named Doris Bither alleged the ghosts of three Asian men were raping her.
  Fact 0.0: The Doris Bither case is also known as the Entity hauntings.
  Fact 0.1: The Doris Bither case was an alleged haunting.
  Fact 0.2: The alleged haunting occurred in 1974.
  Fact 0.3: The alleged haunting occurred at Culver City, California.
  Fact 0.4: Doris Bither alleged that the ghosts of three Asian men were raping her.
Sentence 1: The Entity is a 1982 American horror film directed by Sidney J. Furie and written by Frank De Felitta, who adapted his 1978 novel of the same name.
  Fact 1.0: The Entity is a 1982 American horror film.
  Fact 1.1: The Entity was directed by Sidney J. Furie.
  Fact 1.2: The Entity was written by Frank De Felitta.
  Fact 1.3: Frank De Felitta adapted his 1978 novel of the same name for The Entity.
Sentence 2:  Like the novel, the film is based on the 1974 Doris Bither case.
  Fact 2.0: The film is based on the 1974 Doris Bither case.
  Fact 2.1: The novel is also based on the 1974 Doris Bither case.

Retrieved items:
<item 1>
The Entity
The Entity is a 1982 American horror film directed by Sidney J. Furie and written by Frank De Felitta, who adapted his 1978 novel of the same name.

 It stars Barbara Hershey as a woman who is raped and tormented by an invisible assailant.

 Despite being filmed and planned for a release in 1981, the movie was not released in worldwide theaters until September 1982 and February 1983 in the United
States.

 Like the novel, the film is based on the 1974 Doris Bither case.
</item 1>

<item 2>
Little Fauss and Big Halsy
Little Fauss and Big Halsy is a 1970 film directed by Sidney J. Furie, starring Robert Redford and Michael J. Pollard, also featuring Lauren Hutton, Noah Beery,
Jr. and Lucille Benson.
</item 2>

<item 3>
Doctor Blood's Coffin
Doctor Blood's Coffin is a 1961 British horror film directed by Sidney J. Furie.

 Kieron Moore stars as a mad scientist who reanimates the dead.
</item 3>

<item 4>
The 'Burbs
The 'Burbs is a 1989 American comedy thriller film directed by Joe Dante starring Tom Hanks, Bruce Dern, Carrie Fisher, Rick Ducommun, Corey Feldman, Wendy
Schaal and Henry Gibson.

 The film was written by Dana Olsen, who also has a cameo in the movie.

 The film pokes fun at suburban environments and their eccentric dwellers.
</item 4>

<item 5>
Cannibal Holocaust
Cannibal Holocaust is a 1980 Italian cannibal horror film directed by Ruggero Deodato from a screenplay by Gianfranco Clerici.

 It stars Carl Gabriel Yorke, Robert Kerman, Francesca Ciardi, Perry Pirkanen, and Luca Barbareschi.

 Influenced by the works of Mondo director Gualtiero Jacopetti, the film was inspired by Italian media reporting of Red Brigade terrorism.

 The coverage included news reports Deodato believed to be staged, an idea which became an integral aspect of the film's story.

 "Cannibal Holocaust" was filmed primarily in the Amazon rainforest of Colombia with indigenous tribes interacting with American and Italian actors.
</item 5>

<item 6>
Obsession (1976 film)
Obsession is a 1976 psychological thriller/mystery film directed by Brian De Palma, starring Cliff Robertson, Geneviève Bujold, John Lithgow, and Stocker
Fontelieu.

 The screenplay was by Paul Schrader, from a story by De Palma and Schrader.

 Bernard Herrmann provided the film's soundtrack prior to his death in 1975.

 The story is about a New Orleans businessman who is haunted by guilt following the death of his wife and daughter during a kidnapping-rescue attempt.

 Years after the tragedy, he meets and falls in love with a young woman who is the exact look-alike of his long dead wife.
</item 6>

<item 7>
Shadows of the Night (film)
Shadows of the Night is a 1928 American drama silent film directed by D. Ross Lederman and written by Robert E. Hopkins and D. Ross Lederman.

 The film stars Flash the Dog, Lawrence Gray, Louise Lorraine, Warner Richmond and Tom Dugan.

 It was released on October 26, 1928, by Metro-Goldwyn-Mayer.
</item 7>

<item 8>
Sheila Levine Is Dead and Living in New York
Sheila Levine Is Dead and Living in New York is a 1975 film directed by Sidney J. Furie, about a shy young woman who moves to New York City and falls in love
with the boyfriend of her extroverted roommate.

 The film was co-written by Kenny Solms and Gail Parent, and based on her novel.

 The film was shot on location in New York City.
</item 8>

<item 9>
Foxes (soundtrack)
Foxes is the soundtrack to the 1980 film of the same name, starring Jodie Foster, Scott Baio, Sally Kellerman, Randy Quaid as well as The Runaways' lead singer
Cherie Currie.

 The double-album was released on the disco label Casablanca Records.
</item 9>

<item 10>
The Rocky Horror Picture Show
The Rocky Horror Picture Show is a 1975 British-American musical screwball comedy horror film by 20th Century Fox produced by Lou Adler and Michael White and
directed by Jim Sharman.

 The screenplay was written by Sharman and actor Richard O'Brien, who appears in the film, which is based on the 1973 musical stage production "of the same
title", with music, book, and lyrics by O'Brien.

 The production is a parody tribute to the science fiction and horror B movies of the 1930s through to the early 1970s.

 Along with O'Brien, the film stars Tim Curry, Susan Sarandon, and Barry Bostwick and is narrated by Charles Gray with cast members from the original Royal
Court Theatre, Roxy Theatre, and Belasco Theatre productions.
</item 10>

<item 11>
Night of the Living Dead
Night of the Living Dead is a 1968 American independent horror film, directed by George A. Romero, starring Duane Jones and Judith O'Dea.

 It was completed on a $114,000 budget and premiered October 1, 1968.

 The film became a financial success, grossing $12 million domestically and $18 million internationally.

 It has been a cult classic ever since.

 "Night of the Living Dead" was heavily criticized at its release for its explicit gore.

 It eventually garnered critical acclaim and has been selected by the Library of Congress for preservation in the National Film Registry, as a film deemed
"culturally, historically, or aesthetically significant".
</item 11>

<item 12>
The Snake Woman
The Snake Woman is a low budget 1961 British horror film directed by Sidney J. Furie and starring Susan Travers, John McCarthy.
</item 12>

<item 13>
Midnight (1934 film)
Midnight is a 1934 American drama film directed by Chester Erskine and starring Sidney Fox, O.P. Heggie, Henry Hull and Margaret Wycherly.

 The film was produced for Universal and was shot on a modest budget of $50,000 at Thomas Edison Studios, which producer/director Chester Erskine had re-opened
specifically for the shoot.
</item 13>

<item 14>
Body Count (1987 film)
Body Count (released in Italy as Camping del Terrore/ Camping Terror) is a 1986 slasher film directed by Ruggero Deodato.

 It was released in Germany as "Body Count: Die Mathematik des Schreckens", and in Denmark as "Shamen".
</item 14>

<item 15>
Fatal Vision (disambiguation)
Fatal Vision is the 1983 true crime book by Joe McGinniss which lies at the center of the "Fatal Vision" controversy.
</item 15>

<item 16>
Riot on Sunset Strip
Riot on Sunset Strip is a 1967 counterculture-era exploitation movie, released by American International Pictures.

 It was filmed and released within four months of the late-1966 Sunset Strip curfew riots.
</item 16>

<item 17>
Doris Bither case
The Doris Bither case, also known as the Entity hauntings, was an alleged haunting which occurred in 1974 at Culver City, California where a woman named Doris
Bither alleged the ghosts of three Asian men were raping her.

 The case inspired Frank De Felitta's 1978 book "The Entity" which was made into a 1982 film of the same name starring Barbara Hershey.
</item 17>

<item 18>
Hardcore (1979 film)
Hardcore is a 1979 American crime drama film written and directed by Paul Schrader and starring George C. Scott, Peter Boyle and Season Hubley.

 The story concerns a father searching for his daughter, who has vanished only to appear in a pornographic film.

 Writer-director Schrader had previously written the screenplay for Martin Scorsese's "Taxi Driver", and both films share a theme of exploring an unseen
subculture.
</item 18>

<item 19>
Night Life (film)
Night Life is a 1989 American zombie comedy film directed by David Acomba and starring Scott Grimes, John Astin, and Cheryl Pollak.

 It centers around a high school nerd named Archie Melville who is harassed from beyond the grave by the zombie corpses of his former high school bullies
(recently deceased) after they are brought back to life by a freak lightning storm.

 It is also known as Grave Misdemeanors.
</item 19>

<item 20>
Fatal Vision (miniseries)
Fatal Vision is a 1984 American television miniseries based on the account, in the book of the same name, of the murders in 1970 at Fort Bragg of the wife and
daughters of U.S. Army officer Jeffrey R. MacDonald.
</item 20>
=== END ITEM id=bc14bb64da92843c ===

=== ITEM id=8c76c5b1fd0ca543 ===
Gold sentences and facts:
Sentence 0:  For almost 20 years, it held the record for selling 2 million copies in the UK in the fastest time, doing so in 42 days; in 2015, Adele surpassed the record when her album "25" took just 29 days to reach the landmark.
  Fact 0.0: For almost 20 years, a record (held by a subject not named in this sentence) stood for selling 2 million copies in the UK in the fastest time.
  Fact 0.1: The record for selling 2 million copies in the UK in the fastest time was set in 42 days.
  Fact 0.2: In 2015, Adele surpassed the record.
  Fact 0.3: Adele's album '25' took just 29 days to reach the 2 million copies landmark.
Sentence 1:  At the 51st Grammy Awards in 2009, Adele received the awards for Best New Artist and Best Female Pop Vocal Performance.
  Fact 1.0: The 51st Grammy Awards were held in 2009.
  Fact 1.1: Adele received the Best New Artist award at the 51st Grammy Awards.
  Fact 1.2: Adele received the Best Female Pop Vocal Performance award at the 51st Grammy Awards.

Retrieved items:
<item 1>
List of Billboard 200 number-one albums of 2002
The band Creed continued its eight week long run on the chart but is credited as the longest running album 2001.

 Jennifer Lopez earned her second number one album on the charts with "", which became the highest first week sales of a remix album at the time.

 R&B artist Ashanti earned her first number one album with her self-titled debut album "Ashanti", which opened up with first week sales of 503,000 copies in its
first week alone.

 Puff Daddy earned his first number one album since "No Way Out" back in 1997.

 Rapper Jay-Z earned his fifth chart topper with "", which opened up with first week sales of 545,000 copies alone.

 Heavy metal band Disturbed earned its first number one album on the chart with "Believe", which opened up with first week sales of 284,000 copies alone.

 Country music singer Shania Twain's album "Up!

"
</item 1>

<item 2>
Japan Record Award for Best New Artist
The Japan Record Award for Best New Artist (最優秀新人賞 ) is awarded annually.

 Until the 10th Japan Record Awards it was called New Artist Award, since 11th — Best New Artist Award.

 At present all nominees for the Best New Artist Award are awarded the New Artist Award.
</item 2>

<item 3>
Adele
Adele Laurie Blue Adkins (born 5 May 1988) ( ) is an English singer-songwriter.

 After graduating from the BRIT School for Performing Arts and Technology in 2006, Adele was given a recording contract by XL Recordings after a friend posted
her demo on Myspace the same year.

 In 2007, she received the Brit Awards "Critics' Choice" award and won the BBC Sound of 2008 poll.

 Her debut album, "19", was released in 2008 to commercial and critical success.

 It is certified seven times platinum in the UK, and three times platinum in the US.

 The album contains her first song, "Hometown Glory", written when she was 16, which is based on her home suburb of West Norwood in London.

 An appearance she made on "Saturday Night Live" in late 2008 boosted her career in the US.

 At the 51st Grammy Awards in 2009, Adele received the awards for Best New Artist and Best Female Pop Vocal Performance.
</item 3>

<item 4>
List of accolades received by Grand Theft Auto V
Within twenty-four hours of its release, "Grand Theft Auto V" generated more than $815.7 million in worldwide revenue, equating to approximately 11.21 million
copies sold for Take Two.

 Three days after release, the game had surpassed one billion dollars in sales, making it the fastest selling entertainment product in history.
</item 4>

<item 5>
Mexico Espanol Airplay
Mexico Espanol Airplay is a record chart published weekly by "Billboard" magazine for Spanish language singles released in Mexico.

 According to "Billboard"' s electronic database, the first chart was published on October 1, 2011, with the track "Amor Clandestino" by Mexican band Maná at
number one; in the same year, fellow Mexican duo Jesse & Joy reached the top of the chart with their single "¡Corre!

", the first of their six number-one singles in the chart, the most for any act. "

¡Corre!"

 also won the Latin Grammy Awards for Record of the Year and Song of the Year in 2012.

 Starting on December 1, 2012, Mexican singer Thalía spent 10 non-consecutive weeks at number-one with "Manías", the first single from the album "Habítame
Siempre", which won the Lo Nuestro Award for Pop Album of the Year. "

Hoy Tengo Ganas de Ti" by Mexican artist Alejandro Fernández and American singer Christina Aguilera reached number-one in 2013, and also peaked at number four
in Spain.
</item 5>

<item 6>
Billboard Year-End
"Billboard" Year-End charts are a cumulative measure of a single or album's performance in the United States, based upon the "Billboard" magazine charts during
any given chart year.

 "Billboard's" "chart year" runs from the first Billboard "week" of December to the final week in November, but because the Billboard week is dated in advance
of publication, the last calendar week for which sales are counted is usually the third week in November.

 This altered calendar allows for "Billboard" to calculate year-end charts and release them in time for its final print issue in the last week of December.

 Prior to incorporating chart data from Nielsen SoundScan (from 1991), year-end charts were calculated by an inverse-point system based solely on a title's
performance (for example a single appearing on the "Billboard" Hot 100 would be given one point for a week spent at position 100, two points for a week spent at
position ninety-nine, and so forth, up to 100 points for each week spent at number one).

 Other factors including the total weeks a song spent on the chart and at its peak position were calculated into its year-end total.
</item 6>

<item 7>
MTV Video Music Award for Best New Artist
The MTV Video Music Award for Best New Artist have been given out since the first annual MTV Video Music Awards in 1984.

 From then to 2006, the award was named Best New Artist in a Video.

 In 2007 its name was changed to Best New Artist, as the category underwent a format change to award the artist's body of work for the full year rather than a
specific video.

 For the 2008 ceremony, though, while the award retained its 2007 name, it returned to the format of awarding a specific video rather than the artist's full
body of work.

 The category was later renamed Artist to Watch through 2013 to 2015 while still keeping the format of an award going to a certain video.
</item 7>

<item 8>
For Those Who Think Young (album)
For Those Who Think Young, appearing on the album cover as (for those who think young) and originally to be entitled for those who think jung, was the third
album by Canadian new wave band Rough Trade; it was released in 1981 (True North TN-48 in Canada; Boardwalk NB-33261-1, US; Big Time, UK; CBS 85385, The
Netherlands).

 It climbed to #9 in Canada on the "RPM" Top 50 Albums Chart on November 7, 1981 (putting it at #1 on the CANCON Chart listing), and held the position for three
weeks, dropping out of the Top 50 after sixteen weeks on February 6 of the following year.

 It was certified gold in Canada by the CRIA on November 1, 1981.

 The single "All Touch" gave the band its biggest commercial success, reaching #12 in Canada on the "RPM" Top 50 Singles Chart (#2 on the CANCON Chart) and #58
on the U.S. ""Billboard" Hot 100".
</item 8>

<item 9>
Paul Epworth
Paul Richard Epworth (born 25 July 1974 in Bishop's Stortford, Hertfordshire) is an English music producer, musician, and songwriter.

 His production and writing credits include Adele, Rihanna, and Maxïmo Park amongst many others.

 On 12 February 2012 at the 54th Grammy Awards, Epworth won four Grammy Awards for Producer of the Year, Album of the Year (Adele's "21"), and Song of the Year
and Record of the Year (for "Rolling in the Deep").

 He won the Academy Award for Best Original Song alongside Adele, for "Skyfall".

 His sister Mary Epworth is a singer and songwriter.

 He is a member of the Music Producers Guild.

 He also has a record label, Wolf Tone, whose artists include Glass Animals, Rosie Lowe and Plaitum.

 He has won 'Producer of the Year' at the BRIT Awards three times, the most recent in 2015.

 At the 59th Grammy Awards in 2017, Epworth won a Grammy for Album of the Year for his work on Adele's 25".
</item 9>

<item 10>
Billboard Year-End
The same method was used for albums based on the "Billboard" 200, and songs appearing on the other charts (e.g. Hot Country Singles).
</item 10>

<item 11>
Age of Chance
Age of Chance were a British alternative rock-dance crossover band from Leeds, England active from 1985 to 1991.

 They were perhaps most known for their mutant metallic cover of Prince's "Kiss" which topped the UK Indie Chart in 1986, and peaked at No. 50 in the UK Singles
Chart in January the following year.

 Despite signing for major label Virgin, and being favourites with the UK music press, they never enjoyed a major hit in the UK, although "Don't Get Mad… Get
Even" reached No. 8 on the US "Billboard" Hot Dance/Club Play chart.
</item 11>

<item 12>
List of Billboard 200 number-one albums of 2002
The highest-selling albums and EPs in the United States are ranked in the "Billboard" 200, published by "Billboard" magazine.

 The data are compiled by Nielsen Soundscan based on each album's weekly physical and digital sales.

 25 acts achieved number one albums during this year with artist such as Nelly and Shania Twain who had their albums debut at number one on the chart.

 Rapper Eminem's "The Eminem Show" is the best selling album of 2002 selling over approximately 7.6 million copies by the end of the year.

 It is also the longest running album of 2002 spending six non-consecutive weeks the chart and was known for its first full week of sales debut of 1.322 million
copies which Nielsen SoundScan scanned as the sixth largest sales of all time in its first week.

 Its debut of 1.322 million copies has still not been matched by any album today since except for Taylor Swift's album "1989", which opened with first week
sales of 1.279 million copies.
</item 12>

<item 13>
These Hopeful Machines
These Hopeful Machines is the Grammy-nominated sixth studio album by American electronic musician BT.

 Released on February 1, 2010, the album sees collaborations with the likes of JES, Rob Dickinson, Christian Burns and Kirsty Hawkshaw, also featuring a cover
of "The Ghost in You" by The Psychedelic Furs.

 Because some tracks exceed 10 minutes in length, the album spans two discs with six tracks on each.

 In an effort to make the album more accessible to casual listeners, the record was eventually re-issued as a single-disc version with shorter tracks, titled
"These Humble Machines".

 In addition, the album would later spawn a double disc remix edition titled "These Re-Imagined Machines", also featured as a "Limited Collector’s Edition Box
Set".

 With great reception from the critics, the album was nominated for the 2011 Grammy Awards under Best Electronic/Dance Album.
</item 13>

<item 14>
Elton John
Sir Elton Hercules John, (born Reginald Kenneth Dwight; 25 March 1947), is an English singer, pianist, and composer.

 He has worked with lyricist Bernie Taupin as his songwriting partner since 1967; they have collaborated on more than 30 albums to date.

 In his five-decade career Elton John has sold more than 300million records, making him one of the best-selling music artists in the world.

 He has more than fifty Top 40 hits, including seven consecutive No. 1 US albums, 58 "Billboard" Top 40 singles, 27 Top 10, four No. 2 and nine No. 1.

 For 31 consecutive years (1970–2000) he had at least one song in the "Billboard" Hot 100.

 His tribute single, re-penned in dedication to the late Princess Diana, "Candle in the Wind 1997" sold over 33million copies worldwide and is the best-selling
single in the history of the UK and US singles charts.

 He has also composed music, produced records, and has occasionally acted in films.
</item 14>

<item 15>
Encore (Eminem album)
Encore (stylized as ƎNCORE) is the fifth studio album by American rapper Eminem.

 It was released by Aftermath Entertainment, Shady Records, and Interscope Records.

 Its release was set for November 16, 2004, but was moved up to November 12 (coincidentally, exactly eight years to the day since his debut album, "Infinite",
was released) after the album was leaked to the Internet.

 "Encore" sold 710,000 copies in its first three days, and went on to sell over 1.5 million copies in its first two weeks of release in the United States,
certified quadruple-platinum that mid-December.

 Nine months after its release, worldwide sales of the album stood at 11 million copies.

 By December 2016, the album had sold over 5 million copies in the United States and more than 23 million copies worldwide.
</item 15>

<item 16>
List of Billboard 200 number-one albums of 2002
Country music singer Shania Twain's album "Up!

" opened up with a huge first week sales of 857,000 copies in its first week alone, giving her the recognition of the highest first week sales of her career and
second highest of the year, only behind Eminem's "The Eminem Show" and at the time the fastest selling solo female album ever.

 Nelly's album "Nellyville" opened up with his highest first week sales of his career which logged on with huge sales of 714,000 copies in its first week alone,
which beat his sales of his debut album "Country Grammar", which opened up with first week sales of 235,000 copies.

 Country singer Alan Jackson album "Drive" gave him his first number one album on the chart and opened up with first week sales of 211,000 copies alone.
</item 16>

<item 17>
Two Horizons
Two Horizons is the fifth solo album by Irish singer Moya Brennan.

 It is her first full-length release under the name "Moya Brennan", as opposed to "Máire Brennan".

 The album was predominantly recorded in her home studio in Dublin and was nominated for a Grammy award.

 The album was recorded between 2002–2003 and first became available on 23 October 2003.

 It is also Brennan's first non-Christian album since her 1993 recording Misty Eyed Adventures.

 It is the most successful of her solo albums to date and the second to be Grammy-nominated.
</item 17>

<item 18>
Catfish and the Bottlemen
Catfish and the Bottlemen are a British rock band, formed in Llandudno, Wales in 2007.

 Their debut album, "The Balcony", reached number 10 in the UK Albums Chart and achieved Platinum status on 30 December 2016.

 The band have toured in South America, Japan, UK, Europe, North America, and Australia and have featured in a number of festivals including Lollapalooza,
Glastonbury, Latitude, Community festival, Reading and Leeds, T in the Park, Governors Ball and Bonnaroo.

 They won a Brit Award for British Breakthrough act on 24 February 2016.

 On 27 May 2016, they released their second album, "The Ride".
</item 18>

<item 19>
The Boxer (Kele Okereke album)
The Boxer is the debut solo album by Kele Okereke, the lead singer of British indie rock band Bloc Party.

 Okereke released the album under the professional name of Kele on 21 June 2010.

 As promotion, he uploaded the songs "Rise" and "Walk Tall" to his personal website on 13 May.

 The first single from "The Boxer" was "Tenderoni", released on 14 June, and the second, "Everything You Wanted", on 16 August.

 The album's third single "On The Lam" was released on 25 October.
</item 19>

<item 20>
Robson &amp; Jerome (album)
Robson & Jerome is the debut studio album by British singing duo Robson & Jerome.

 It was released in the UK in 1995 by RCA Records, and reached number one on the UK Albums Chart.

 It was the Christmas number one album of 1995, and was the biggest-selling album of the year, with sales of 2,040,000.

 For almost 20 years, it held the record for selling 2 million copies in the UK in the fastest time, doing so in 42 days; in 2015, Adele surpassed the record
when her album "25" took just 29 days to reach the landmark.
</item 20>
=== END ITEM id=8c76c5b1fd0ca543 ===
