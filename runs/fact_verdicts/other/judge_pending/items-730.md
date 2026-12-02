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

=== ITEM id=3fa8cdab893edf2b ===
Gold sentences and facts:
Sentence 0: Yadava ( Golla )
  Fact 0.0: The text lists Golla in parentheses after Yadava.

Retrieved items:
<item 1>
List of Telugu castes
Mutrasi Tenugollu Munnurukapu ( Telangana ) Nagavasam ( Nagavamsa ) Neeli ( Nelli ) Pollinativelama ( of Srikakulam & Visakhapatnam Districts ) Poosala Passi
Rangarez or Bhavasara Kshatriya Sadhuchetty Satani ( Chattadasrivaishnava , Chatadi ) Tammali Turupu Kapu and Gajula Kapu of Srikakulam , Vizianagram &
Visakhapatnam Districts who are subject to social customs of divorce & remarriages among their women Uppara or Sagara Vanjara ( Vanjari ) Yadava ( Golla ) Pala
- Ekari Ayyaraka Nagaralu Pondara Lodh , Lodha , Lodhi Kurakula Kasi kapadi Gajula Balija ( who are traditionally associated with selling of Bangles ) Vannia
Vanniar Vannikula - Kshatriya Sarollu Atirasa ( of Polavaram , Gopalapuram , Koyyalagudem , Buttayagudem ,
</item 1>

<item 2>
The excerpt lists candidates in the 2014 Andhra Pradesh Assembly election. Constituencies 207–220 include seats around Guntur, with YSRCP candidates such as
Musthafa Shaik and Pinnelli Ramakrishna Reddy, and TDP candidates including Dhulipalla Narendra Kumar and Kodela Siva Prasad Rao; constituency 221 is in
Prakasam. It also names candidates for constituencies 290–294 around Chittoor, including
</item 2>

<item 3>
The excerpt lists Andhra Pradesh Assembly election candidates for constituencies 162–177. It names candidates for Mummidivaram through Narasapuram, including
Chirla Jaggi Reddy (YSRCP), Vegulla Jogeshwara Rao, Gorantla Buchhaiah Chowdary, Jyothula Venkata Apparao and Kothapalli Samuel Jawahar (TDP), and Aakula
Sathyanarayana (BJP). Van
</item 3>

<item 4>
List of Telugu castes
Overseas Development Institute . p. 12 . Jump up ^ Vaugier - Chatterjee , Anne ( 2012 ) , `` Two Dominant Castes : The Socio - political System in Andhra
Pradesh '' , in Jaffrelot , Christophe ; Kumar , Sanjay , Rise of the Plebeians ? : The Changing Face of the Indian Legislative Assemblies , Routledge , p. 280
, ISBN 978 - 1 - 136 - 51662 - 7 Jump up ^ `` Central List Of Other Backward Classes '' . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=List_of_Telugu_castes&oldid=825334364 '' Categories : Indian castes Telugu society Social groups of Andhra Pradesh
Social groups of Telangana Hidden categories : Wikipedia indefinitely semi-protected pages Talk View source Contents About Wikipedia తెలుగు Edit links This page
was last edited on 12 February 2018 , at 20 : 29 . About Wikipedia
</item 4>

<item 5>
List of Telugu castes
List of telugu castes - wikipedia List of telugu castes Jump to : navigation , search Telugu society is nowadays officially classified into a number of groups ,
some of which align with the concept of caste . Contents ( hide ) 1 Forward Classes 2 Backward Classes 3 See also 4 References Forward Classes Forward castes do
not qualify for government reservations . Those present in Andhra Pradesh are : Brahmin Kamma Kapu Komati Kshatriya Reddy Velama Some communities within these
groups are instead classified under other categories , as noted below . Backward Classes Some communities are classified as Other Backward Classes due to social
, financial , educational , and / or political discrimination . Agnikulakshatriya Palli Vadabalija Bestha Jalari Gangavar Gangaputra Goondla Vanyakulakshtriya
Vannekapu Vannereddi Pallikapu Pallireddi Nayyala Pattapu Balasanthu , Bahurupi Bandara Budabukkala Rajaka , Chakali ,
</item 5>

<item 6>
The 2014 Andhra Pradesh Assembly excerpt lists Kodali Sri Venkateswara Rao (YSRCP; constituency number unstated), then constituencies 192–207: Kaikalur—Kamineni
Srinivasa Rao (BJP); Pedana—Kagitha Venkat Rao (TDP); Machilipatnam—Kollu Ravindra; Avanigadda—Mandali Buddha Prasad; Pamarru (SC)—U
</item 6>

<item 7>
List of Telugu castes
Puragiri Kshatriya ) Nessi or Kurni Padmasali ( Sali , Saliyan , Pattusali , Senapathulu , Thogata Sali ) Srisayana ( Segidi ) Swakulasali Thogata , Thogati or
Thogata Veerakshatriya Viswabrahmin or Viswakarma ( Ausula or Kamsali , Kammari , Kanchari , Vadla or Vadra or Vadrangi and Silpi ) Scheduled Castes converts to
Christianity and their progeny Agaru Arekatika , Katika , Quresh ( Muslim Butchers ) Atagara Bhataraju Chippolu ( Mera ) Gavara Godaba Hatkar Jakkala Jingar
Kandra Koshti Kachi Surya Balija ( Kalavanthula ) , Ganika Krishnabhalija ( Dasari , Bukka , Bukka Ayavar ) Koppulavelama Mathura Mali ( where they are not
Scheduled Tribe ) Mudiraj ,
</item 7>

<item 8>
The excerpts compile partial 2014 Andhra Pradesh Assembly constituency rosters, naming candidates or winners across constituencies in present-day Andhra Pradesh
and Telangana. They include YSRCP, TDP, BJP, AIMIM and TRS representatives, with many winners attributed to TDP or YSRCP; examples include Y.S. Jaganmohan
Reddy, K. Chandrasekhara Rao and Asaduddin Owaisi. A separate section lists Telugu forward and backward
</item 8>

<item 9>
The excerpt lists 2014 Andhra Pradesh Assembly winners across Srikakulam, West Godavari, Anantapur and Chittoor constituencies. TDP won most listed seats. YSRCP
winners included Kalamata Venkataramana, Kambala Jogulu, Kokkilagadda Rakshana Nidhi, Kodali Sri Venkateswara Rao and Chinthala Ramachandra Reddy. BJP’s P.
Manikyala Rao won
</item 9>

<item 10>
Andhra Pradesh Legislative Assembly election, 2014
Prabhakar Chowdary 273 Kalyandurg Hanumatharaya Chowdari 274 Raptadu Paritala Sunitha 275 Madakasira K Eeranna 276 Hindupur Nandamuri Balakrishna 277 Penukonda
BK Partha Sarathi 278 Puttaparthi Palle Raghunatha Reddy 279 Dharmavaram Suryanarayana 280 Kadiri Chand Basha Chittoor 281 Thamballapalle G. Shankar Yadav TDP
282 Pileru Chinthala Ramachandra Reddy YSRCP 283 Madanapalle D Thippa Reddy 284 Punganur P Ramachandra Reddy 285 Chandragiri C Bhaskar Reddy 286 Tirupati
Mannuru Suguna TDP 287 Srikalahasti Bojjala Gopala Krishna Reddy 288 Satyavedu Talari Aditya 289 Nagari R.K.
</item 10>

<item 11>
Andhra Pradesh Legislative Assembly election, 2014
Kodali Sri Venkateswara Rao YSRCP 192 Kaikalur Kamineni Srinivasa Rao BJP 193 Pedana Kagitha Venkat Rao TDP 194 Machilipatnam Kollu Ravindra 195 Avanigadda
Mandali Buddha Prasad 196 Pamarru ( SC ) Uppuleti Kalpana YSRCP 197 Penamaluru Bodepudi Prasad TDP 198 Vijayawada West Jallel Khan TDP 199 Vijayawada Central
Bonda Umamaheswara Rao TDP 200 Vijayawada East Gadde Ramamohan 201 Mylavaram Devineni Uma Maheswara Rao 202 Nandigama ( SC ) Thangirala Sowmya 203 Jaggayyapeta
Sreeram Rajagopal ( Tataiah ) Guntur 204 Pedakurapadu Sridhar 205 Tadikonda ( SC ) Tenali Sravana Kumar 206 Mangalagiri Aalla Ramakrishna Reddy YSRCP 207
Ponnuru Dhulipalla Narendra Kumar
</item 11>

<item 12>
List of Telugu castes
Buragana Kalinga , Buragam Kalinga , Pandiri Kalinga , Kalinga Kepmare or Reddika Mondepatta Mondipatta Nokkar Pariki Muggula Yata Chopemari Kaikadi
Joshinandiwala Odde Oddilu Vaddi Vaddelu Mandula Mehtar ( Muslim ) Kunapuli Achukatlavandlu Aryakshatriya , Chittari , Giniyar , Chitrakara , Nakhas Devanga
Ediga Gowda ( Gamalla , Kalalee ) Goundla Settibalija ( of Visakhapatnam , East Godavari , West Godavari and Krishna District ) Dudekula , Laddaf , Pinjari or
Noorbash Gandla , Telikula , Devathilakula Jandra Kummara or Kulala or Salivahana Karikalabhakthulu Kaikolan or Kaikola ( Sengundam or Sengunther )
Karnabhakthulu Kuruba or Kuruma Nagavaddilu Neelakanthi Patkar ( Khatri ) Perika ( Perike Balija ,
</item 12>

<item 13>
List of Telugu castes
Bahurupi Bandara Budabukkala Rajaka , Chakali , Vannar Dasari ( formerly engaged in Bhikshatana ) Dommara Gangiredlavaru Jangam whose traditional occupation is
begging Jogi Katipapala Korcha , Koracha Medari or Mahendra Mondivaru Mondibanda Banda Nayi - Brahmin ( Mangali , Mangala , Bhajanthri ) Vamsha Raj Pamula
Pardhi ( Mirshikari , Nirshikari ) Pambala Peddammavandlu , Devaravandlu , Yellammavandlu , Mutyalammavandlu Veeramushti ( Neetikotala ) , Veerabhadreeya
Valmiki Boya ( Boya Bedar , Kirataka Nishadi , Yellappi , Yellapu / Yellapondlu , Pedda Boya ) Talayari , Chunduvallu Gudala Kanjara - Bhatta Kinthala Kalinga ,
Buragana Kalinga , Buragam Kalinga , Pandiri Kalinga ,
</item 13>

<item 14>
Andhra Pradesh Legislative Assembly election, 2014
( SC ) P David raju 222 Darsi Shiddha Raghava Rao TDP 223 Parchur Y SAMBHA SIVA 224 Addanki G Ravi Kumar YSRCP 225 Chirala A Krishnamohan NP 226
Santhanuthalapadu ( SC ) Adimulapau Suresh YSRCP 227 Ongole Damacharla Janardhana Rao TDP 228 Kandukur Pothula Ramarao YSRCP 229 Kondapi ( SC ) DBV Swamy TDP
230 Markapuram Janke Venkata Reddy YSRCP 231 Giddalur Muttumula Ashok Reddy 232 Kanigiri Kadiri Babu rao TDP Nellore 233 Kavali PRATHAP KUMAR REDDY YSRCP 234
Atmakur Mekapati Gautam Reddy 235 Kovur Polamreddy srinivasulu reddy TDP 236 Nellore City P Anil Kumar Yadav YSRCP 237 Nellore Rural K Srihar Reddy 238
Sarvepalli Kakani
</item 14>

<item 15>
The 2014 Andhra Pradesh Assembly had 175 seats. The Telugu Desam Party won 103 and YSR Congress Party 66; the excerpt also lists BJP, independents and Navodayam
Party among the parties. District figures show TDP and YSRCP as leading parties across several districts. Listed constituency winners include Sandra Venkata
Veeraiah (TDP), Venkat Rao Jalagam (TRS), Thati Venkateswarlu (YSRCP) and Sun
</item 15>

<item 16>
The excerpt lists Telugu caste communities as officially grouped into forward and backward classes. Forward classes, which do not qualify for government
reservations, include Brahmin, Kamma, Kapu, Komati, Kshatriya, Reddy and Velama. The extensive backward-class list includes many occupational and regional
communities, such as Rajaka, Devanga, Ediga, Padmasali, Viswakarma and Yadava. It notes that some communities’ classifications vary by subgroup or region, and
</item 16>

<item 17>
The excerpt lists Andhra Pradesh Assembly election constituencies and candidates: 246 Kodur—Srinivasulu; 247 Rayachoti—G. Sreekanth; 248 Pulivendula—YS
Jaganmohan Reddy; 249 Kamalapuram—Raveendranath Reddy; 250 Jammalamadugu—Adinarayana Reddy; 251 Proddatur—Rachamallu Siva Prasad Reddy;
</item 17>

<item 18>
The excerpt is a partial list of winners in the 2014 Andhra Pradesh Legislative Assembly election: constituencies 237–247 (Nellore and Kadapa districts) and
257–272 (Kurnool and Anantapur districts). It names candidates including Kakani Govardhan Reddy, Pasham Sunil Kumar, Bollineni Ramarao, Buggana RajaReddy, and
J.C. Prabhakar Reddy. TDP and Y
</item 18>

<item 19>
List of Telugu castes
Gopalapuram , Koyyalagudem , Buttayagudem , Chagallu Mandals of West Godavari Distt. and Devipattanam , Korukonda and Gokavaram Mandals of East Godavari
District ) Patra Sikligar Siddula Gudia / Gudiya ( confined to Srikakulam , Vizianagaram and Visakhapatnam Districts only ) Kurmi ( confined to Telangana Region
and also Krishna District only ) Budubunjala / Bhunjwa / Bhadbhunja ( confined to Hyderabad and Ranga Reddy Districts only ) Lakkamari Kapu ( confined to
Telangana Region only ) See also Scheduled Castes and Scheduled Tribes List of Scheduled Tribes in India # Andhra Pradesh References Jump up ^ Srinivasulu , K.
`` Caste , Class and Social Articulation in Andhra Pradesh : Mapping Differential Regional Trajectories '' ( PDF ) . Overseas Development Institute . p. 12 .
</item 19>

<item 20>
The excerpt is a partial constituency-by-constituency roster for the 2014 Andhra Pradesh Assembly election, covering seats in Adilabad, Nizamabad, Karimnagar,
Medak and Ranga Reddy. Listed winners include Jogu Ramanna, Kalvakuntla Vidyasagara Rao, K. Tarakarama Rao (KTR), Eatela Rajendar, Harish Rao, Kalvakuntla
Chandrasekhara Rao and N.V.S.S
</item 20>
=== END ITEM id=3fa8cdab893edf2b ===

=== ITEM id=5ce11e403b1eb0da ===
Gold sentences and facts:
Sentence 0: People 's Postcode Lottery has a number of celebrity `` ambassadors '' . In March 2018 , these included David Attenborough , Clare Balding , Brian Blessed , Judi Dench , Shobna Gulati , Tim Healy , Stephen Jardine , Ellen MacArthur , Aggie MacKenzie , Carey Mulligan , John Stapleton and Emma Thompson . Fiona Phillips became an ambassador for People 's Postcode Lottery at the end of 2012 , leading the organisation 's DRTV campaigns .
  Fact 0.0: People's Postcode Lottery has a number of celebrity 'ambassadors'.
  Fact 0.1: In March 2018, the celebrity ambassadors of People's Postcode Lottery included David Attenborough.
  Fact 0.2: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Clare Balding.
  Fact 0.3: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Brian Blessed.
  Fact 0.4: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Judi Dench.
  Fact 0.5: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Shobna Gulati.
  Fact 0.6: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Tim Healy.
  Fact 0.7: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Stephen Jardine.
  Fact 0.8: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Ellen MacArthur.
  Fact 0.9: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Aggie MacKenzie.
  Fact 0.10: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Carey Mulligan.
  Fact 0.11: In March 2018, the celebrity ambassadors of People's Postcode Lottery included John Stapleton.
  Fact 0.12: In March 2018, the celebrity ambassadors of People's Postcode Lottery included Emma Thompson.
  Fact 0.13: Fiona Phillips became an ambassador for People's Postcode Lottery at the end of 2012.
  Fact 0.14: Fiona Phillips was leading People's Postcode Lottery's DRTV campaigns.

Retrieved items:
<item 1>
The third series featured 12 celebrities: Sarah Greene (1st eliminated), Natalie Pinkham (2nd), Samantha Mumba (3rd), Aggie MacKenzie (4th), Tim Vincent (5th),
Steve Backley (6th), Linda Lusardi (7th), Greg Rusedski (8th), Gareth Gates (9th), Zaraah Abrahams (third place), Chris Fountain (runner-up) and Suzanne Shaw
(winner). Michael Underwood withdrew.
</item 1>

<item 2>
People's Postcode Lottery
References ( edit ) Jump up ^ Gambling Commission Account details Jump up ^ Novamedia Website , About Charity Lotteries section Jump up ^ People 's Postcode
Lottery - Charities webpage Jump up ^ People 's Postcode Lottery - Ambassadors webpage External links ( edit ) Official website Retrieved from ``
https://en.wikipedia.org/w/index.php?title=People%27s_Postcode_Lottery&oldid=836422769 '' Categories : Lotteries in the United Kingdom 2005 establishments in
the United Kingdom Hidden categories : All articles with unsourced statements Articles with unsourced statements from March 2018 Articles lacking sources from
November 2017 All articles lacking sources Articles with a promotional tone from January 2017 All articles with a promotional tone Use dmy dates from September
2014 Use British English from September 2014 Articles with unsourced statements from October 2012 Talk Contents About Wikipedia Add links This page was last
edited on 14 April 2018 , at 18 : 44 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using
this site , you agree to the Terms of Use and Privacy Policy .
</item 2>

<item 3>
People's Postcode Lottery
Beneficiaries ( edit ) A minimum of 32 % goes to various trusts , which in turn provide funding to charities and community projects across Great Britain and
internationally . As an external lottery manager , People 's Postcode Lottery manages several society lotteries promoted by different charities . Over 4,000
causes have received support . Ambassadors ( edit ) People 's Postcode Lottery has a number of celebrity `` ambassadors '' . In March 2018 , these included
David Attenborough , Clare Balding , Brian Blessed , Judi Dench , Shobna Gulati , Tim Healy , Stephen Jardine , Ellen MacArthur , Aggie MacKenzie , Carey
Mulligan , John Stapleton and Emma Thompson . Fiona Phillips became an ambassador for People 's Postcode Lottery at the end of 2012 , leading the organisation
's DRTV campaigns . Presenters Judie McCourt , Danyl Johnson , Jeff Brazier and Matt Johnson visit People 's Postcode Lottery winners to present them with their
cheques , attend Postcode Million events and take part in People 's Postcode Lottery advertising campaigns .
</item 3>

<item 4>
List of owners of English football clubs
$26 M JobServe Coventry City Joy Seppala & Dermot Coleman Sisu Capital Crawley Town The Executors of Bruce Winfield 's Estate Freight transport and inheritance
from marketing services Crewe Alexandra N. Hassall ( 32 % of 60 % holding company ) D. Potts ( 23 % of 60 % holding company ) RJ Rowlinson ( 25 % ) The
Rowlinson Group Exeter City Exeter City FC Supporters ' Trust - Trust Ownership Working Group Supporters Trust Grimsby Town John Fenty ( 42.91 % ) Mike Parker (
22 % ) The Mariners Trust ( 14.13 % ) $18 M Five Star Fish Entrepreneur Supporters Trust Luton Town Luton Town Football Club 2020 LTD Mansfield Town John
Radford Morecambe Peter McGuigan Newport County Newport County AFC Supporters Trust Supporters Trust Notts County Alan Hardy ( 1 ) Paragon ) , private companies
Port Vale Norman Smurthwaite ( 100 % ) $39 M Property Stevenage Phil Wallace ( 91 % ) 05 !
</item 4>

<item 5>
Draft lottery (1969)
Contents ( hide ) 1 Method 2 Origins and consequences 3 Modification 4 Present Day Use 5 References 6 External links Method ( edit ) The days of the year (
including February 29 ) were written on slips of paper . These pieces of paper were then placed in separate plastic capsules that were mixed in a shoebox and
then dumped into a deep glass jar . Capsules were drawn from the jar one at a time . The first number drawn was 258 ( September 14 ) , so all registrants with
that birthday were assigned lottery number 1 . The second number drawn corresponded to April 24 , and so forth . All men of draft age ( born 1944 to 1950 ) who
shared a birth date would be called to serve at once . The first 195 birthdates drawn were later called to serve in the order they were drawn ; the last of
these was September 24 . Also on December 1 , 1969 , a second lottery was held with the 26 letters of the alphabet .
</item 5>

<item 6>
People's Postcode Lottery
People 's Postcode Lottery - wikipedia People 's Postcode Lottery Jump to : navigation , search This article does not cite any sources . Please help improve
this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( November 2017 ) ( Learn how and when to remove this
template message ) This article contains content that is written like an advertisement . Please help improve it by removing promotional content and
inappropriate external links , and by adding encyclopedic content written from a neutral point of view . ( January 2017 ) ( Learn how and when to remove this
template message ) People 's Postcode Lottery is a subscription lottery in Great Britain , run by Postcode Lottery Limited ( Gambling Commission licence numbers
000 - 000829 - N - 102511 and 000 - 000829 - R - 10251 ) .
</item 6>

<item 7>
People's Postcode Lottery
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 7>

<item 8>
Series 1 contestants and results: Tamara Beckwith (1st eliminated), Andi Peters (2nd), Andrea McLean (3rd), John Barrowman (4th), Sean Wilson (5th), Kelly
Holmes (6th), David Seaman (7th), Bonnie Langford (third), Stefan Booth (runner-up), and Gaynor Faye (winner). Series 2 began 20 January 2007 with 11
celebrities; its final was 17 March. Phillip
</item 8>

<item 9>
List of owners of English football clubs
$36 M MYA Cosmetic Surgery Construction Keepmoat Fleetwood Town Andy Pilley ( 98 % ) BES Group Gillingham Paul Scally Milton Keynes Dons Pete Winkelman InterMK
Group Northampton Town David Anthony Cardoza Anthony Michael Cardoza Deborah Jones Trustees of Stuart Wilson Oldham Athletic Simon Corney ( 97 % ) Oxford United
Ian Lenagan Peterborough United Darragh MacAnthony Property Investment Rochdale Chris Dunphy Plymouth Argyle James Brent Portsmouth Michael Eisner $1 B Media ;
former CEO of The Walt Disney Company ; Tornante Rotherham United Tony Stewart 49 % J Stewart 46 % R Stewart 5 % $180 M Lighting industry Scunthorpe United
Peter Swann and family $445 M Retail ; live entertainments ; horse racing Shrewsbury Town Roland Wycherley Southend United Ron Martin Property Walsall Jeff
Bonser Wigan Athletic Dave Whelan 17 !
</item 9>

<item 10>
Draft lottery (1969)
Among men with the same birthdate , the order of induction was determined by the ranks of the first letters of their last , first , and middle names . Anyone
with initials `` JJJ '' would have been first within the shared birthdate , followed by `` JGJ '' , `` JDJ '' , and `` JXJ '' ; anyone with initials `` VVV ''
would have been last . SSS Draft scatterplot of the days of the year ( horizontal ) and their lottery numbers ( vertical ) . December birthdays ( far right )
were assigned many low numbers ( bottom ) , representing early induction , and few high numbers ( top ) . People soon noticed that the lottery numbers were not
distributed uniformly over the year . In particular , November and December births , or dates 306 to 366 , were assigned mainly to lower draft numbers
representing earlier calls to serve ( see figure ) . This led to complaints that the lottery was not random as the legislation required . Analysis of the
procedure suggested that mixing 366 capsules in the shoe box did not mix them sufficiently before dumping them into the jar .
</item 10>

<item 11>
People's Postcode Lottery
In 2017 Novamedia BV threatened to sue the Free Postcode Lottery ( an alternative free service which raises money through advertising and offers daily prizes to
registered users ) on the basis that they were `` passing themselves off '' as the People 's Postcode Lottery . This claim was made in spite of the fact that
the free Postcode lottery was completely free while the Peoples Postcode lottery is a paid for subscription service . Process ( edit ) People 's Postcode
Lottery is a subscription lottery . Players sign up to pay monthly in advance by direct debit or debit card . There are ten draws each month with prizes every
day . A player 's tickets are based on their playing postcode , which is most commonly their home postcode . A given postcode in Britain will usually represent
a group of houses . If more than one resident has tickets in a winning postcode , all playing neighbours collect prizes . In accordance with restrictions under
the Gambling Act 2005 , the maximum amount which can be won by a single ticket is £ 400,000 or 10 % of the total draw proceeds .
</item 11>

<item 12>
In the preceding series, Sam Attwater and Brianne Delcourt won, Laura Hamilton and Colin Ratushniak came second, and Chloe Madeley and Michael Zenezini placed
third. Denise Welch, Jeff Brazier and Johnson Beharry finished seventh, eighth and ninth, respectively. Series 7 began on 8 January 2012. Phillip Schofield
returned, joined by Christine Bleakley; Torvill, Dean and Barber returned as mentors. Robin Cousins was joined on the judging
</item 12>

<item 13>
Torvill and Dean appeared in studio to thank contestants, presenters, judges and viewers for voting. The show had broadcast nine series. Winners named in the
excerpt include Gaynor Faye (series 1), Kyran Bracken (2), Suzanne Shaw (3), Ray Quinn (4), Hayley Tamaddon (5), Sam Attwater (6) and Beth Tweddle (8). A
revival was announced in September 2017: Holly Willoughby and Phillip Schofield
</item 13>

<item 14>
People’s Postcode Lottery is a paid subscription lottery run by Postcode Lottery Limited in Great Britain, using players’ postcodes to determine winners.
Introduced by Novamedia, it launched in northern England in 2005, expanded to Scotland in 2007 and Wales in 2010. Players pay monthly and enter ten draws each
month; neighbours in a winning postcode may share prizes, subject to Gambling Act limits. At least 32% of proceeds goes to trusts supporting charities and
community projects,
</item 14>

<item 15>
People's Postcode Lottery
Contents ( hide ) 1 History 2 Process 3 Beneficiaries 4 Ambassadors 5 Postcode Challenge 6 Sponsorship 7 References 8 External links History ( edit ) The
Postcode Lottery format was introduced by the Dutch company Novamedia BV , which launched its first postcode lottery in the Netherlands in 1989 . Novamedia now
runs six lotteries using cause marketing : Nationale Postcode Loterij , Vrienden Loterij and BankGiro Loterij in the Netherlands , Svenska Postkod Lotteriet in
Sweden , People 's Postcode Lottery in Great Britain and , since July 2016 , Deutsche Postcode Lotterie in Germany . Together , they claim to have contributed
over € 7.9 billion to charitable organisations around the world . People 's Postcode Lottery was launched in the north of England in 2005 as a pilot scheme .
After a successful launch , it expanded into Scotland in 2007 and Wales in July 2010 . The lottery uses cause marketing , claiming to have been established to
raise money for charity and to increase awareness of the work of the various charities and causes supported by its players .
</item 15>

<item 16>
In the preceding series, Hayley Tamaddon (with Daniel Whiston) won, ahead of Gary Lucy (Maria Filippov) and third-place Kieron Richardson (Brianne Delcourt).
Hilary Jones, Sharron Davies, Emily Atack, Mikey Graham, Danny Young and Danniella Westbrook were eliminated sixth through eleventh, respectively. Series 6 ran
from 9 January to 27 March 2011. Though 16 celebrities took part, its first two episodes were
</item 16>

<item 17>
Lynne Hobbs
Barry Clark Christian Clarke Paul Coker Richard Cole Julie Cooper Ashley Cotton Charlie Cotton ( 1986 ) Dotty Cotton Nick Cotton Stella Crawford Beppe di Marco
Bruno and Luisa di Marco Gianni di Marco Rosa di Marco Ray Dixon Jase Dyer Huw Edwards Steve Elliot Nellie Ellis Barry Evans Natalie Evans Roy Evans Fatboy
Ferreira family Conor Flaherty Mary Flaherty Fred Fonseca Arthur Fowler Lisa Fowler Mark Fowler Michelle Fowler Pauline Fowler Ruth Fowler Vicki Fowler Chelsea
Fox Libby Fox Joanne Francis Jodie Gold Vanessa Gold Marge Green Nina Harris Dexter Hartman Julie Haye Alex Healy Christine Hewitt Ted Hills Tony Hills Garry
Hobbs Lynne Hobbs Lofty Holloway Vincent Hubbard Andy Hunter Alan Jackson Bianca Jackson Billie Jackson Blossom Jackson Carmel Jackson Carol Jackson Naima
Jeffery Saeed Jeffery Al Jenkins Greg Jessop Lucas Johnson Danielle Jones Naomi Julien Gita Kapoor Sanjay Kapoor Karim family Yusef Khan Tony King Harold Legg
Donna Ludlow Joe Macer Ryan Malloy Jill Marsden Afia Masood Amira Masood Shabnam Masood Syed Masood Tamwar Masood Zainab Masood Lilly Mattock Josie
</item 17>

<item 18>
The 2013 eighth series began 6 January. Beth Tweddle and Daniel Whiston won; Matt Lapinskas and Brianne Delcourt were runners-up, with Luke Campbell and Jenna
Smith third. Gareth Thomas and Robin Johnstone withdrew. The 2014 ninth, an All-Stars series, began 5 January. The preceding series’ top three were Matthew
Wolfenden (winner), Jorgie Porter (second) and Chico Slimani (third).
</item 18>

<item 19>
People's Postcode Lottery
Postcode Challenge ( edit ) From 2008 to 2010 , People 's Postcode Lottery sponsored Postcode Challenge , a quiz show hosted by Angus Purden on STV .
Sponsorship ( edit ) Novamedia has worked with a number of leading TV production companies and public and commercial broadcasters to support the promotion of
its lotteries . Novamedia inspired and paid Endemol to produce TV game shows such as Deal or No Deal and 1 vs 100 .
</item 19>

<item 20>
For series 2, judge Karen Kresge did not return; five-time European champion Natalia Bestemianova replaced her. Neil Fox, Phil Gayle, Ulrika Jonsson, Stephen
Gately, Kay Burley, Lisa Scott-Lee, Lee Sharpe and Emily Symons were eliminated in that order. Duncan James finished third, Clare Buckfield second, and rugby
player Kyran Bracken won with partner Melanie Lambert. Phillip Schofield confirmed series 3 at the BAFTA
</item 20>
=== END ITEM id=5ce11e403b1eb0da ===

=== ITEM id=e99e8708425e3616 ===
Gold sentences and facts:
Sentence 0: On May 1 , 2017 , Slasher began filming a second season in Orangeville , Ontario , Canada . Shaftesbury Films confirmed that the series will not be returning to Super Channel or Chiller for a second season . However , Netflix acquired the rights to the second season . The second season was released via Netflix on October 17 , 2017 .
  Fact 0.0: Slasher began filming a second season on May 1, 2017.
  Fact 0.1: Slasher filmed its second season in Orangeville, Ontario, Canada.
  Fact 0.2: Shaftesbury Films confirmed that Slasher will not return to Super Channel or Chiller for a second season.
  Fact 0.3: Netflix acquired the rights to the second season of Slasher.
  Fact 0.4: The second season of Slasher was released via Netflix on October 17, 2017.
Sentence 1: The first season , retroactively subtitled The Executioner , was produced in association with the Canadian network Super Channel , Slasher was the first original series by U.S. TV channel Chiller , which premiered the series on Friday , March 4 , 2016 , at 9 : 00 pm EST . Super Channel aired the show 's Canadian premiere on April 1 , 2016 . The series first season , which centered on a mysterious figure billed as `` The Executioner '' terrorizing the fictional town of Waterbury , Canada , was filmed between July and October 2015 in Sudbury , Parry Sound , and Sault Ste . Marie , Ontario .
  Fact 1.0: The first season of Slasher, retroactively subtitled The Executioner, was produced in association with the Canadian network Super Channel.
  Fact 1.1: Slasher was the first original series by U.S. TV channel Chiller.
  Fact 1.2: Chiller premiered the series on Friday, March 4, 2016, at 9:00 pm EST.
  Fact 1.3: Super Channel aired the show's Canadian premiere on April 1, 2016.
  Fact 1.4: The first season of Slasher centered on a mysterious figure billed as 'The Executioner'.
  Fact 1.5: The Executioner terrorized the fictional town of Waterbury, Canada.
  Fact 1.6: The first season was filmed between July and October 2015.
  Fact 1.7: The first season was filmed in Sudbury, Parry Sound, and Sault Ste. Marie, Ontario.

Retrieved items:
<item 1>
Slasher (TV series)
Not wanting to have the show 's killer be `` a mythological creature '' ( as he feels the killers in most slasher films do not have much mystery surrounding
them ) , Martin also uses elements of the traditional whodunit in Slasher : The show 's characters , many of whom have mysterious backgrounds -- and their own
reasons for possibly being the killer -- are featured , explored , and eliminated from consideration , one by one ( either through death or the natural
deductive process ) , until the `` all too human '' killer and their motivations for their actions are revealed . Plot ( edit ) Season 1 : the Executioner (
2016 ) ( edit ) Slasher 's 8 - episode first season centers around Sarah Bennett who , with husband Dylan , moves back to the town of her birth , Waterbury ( a
fictional town in Canada ) , and into her parents ' former home . It was in that house on Halloween Night 1988 where both of her parents , Bryan and Rachel ,
were murdered . Rachel was pregnant with Sarah at the time of her murder , with police discovering the killer holding Rachel 's newborn baby after the slayings
.
</item 1>

<item 2>
Slasher (TV series)
Slasher ( TV series ) - wikipedia Slasher ( TV series ) Jump to : navigation , search Slasher Genre Anthology Horror Slasher Drama Created by Aaron Martin
Starring Katie McGrath Brandon Jay McLaren Steve Byers Patrick Garrow Dean McDermott Leslie Hope Lovell Adams - Gray Jim Watson Christopher Jacot Paulino Nunes
Ty Olsson Joanne Vannicola Sebastian Pigott Madison Cheeatow Melinda Shankar Kaitlyn Leeb Rebecca Liddiard Paula Brancati Composer ( s ) Shawn Pierce Country of
origin Canada Original language ( s ) English No. of seasons No.
</item 2>

<item 3>
Slasher (TV series)
A first trailer for the series would be released on November 26 , 2015 . Unlike most TV series that film their episodes in order , Slasher , under the direction
of Craig David Wallace , was shot as if it were a `` super-sized '' movie : Scenes from multiple episodes were shot at the same time , with the availability of
locations and cast being factored in . The out - of - order schedule allowed the actors to know of their characters ' fates , especially those who had to film
their death scenes one day but return later to film earlier scenes as necessary . As an example of this , Martin cited Mark Ghanimé 's first day on set , when
his character , Justin Faysal , was laid out in a casket for a scene early in Slasher 's third episode ( Justin 's death , which took place in Episode 2 , would
be filmed later on ) . On May 1 , 2017 , Slasher began filming a second season in Orangeville , Ontario , Canada . Shaftesbury Films confirmed that the series
will not be returning to Super Channel or Chiller for a second season .
</item 3>

<item 4>
Slasher (TV series)
They 're all bright eyed , bushy tailed , ready to live an alternative lifestyle in the midst of nature . Quite different from how it is now . Especially with a
chainsaw revving in the distance . Renée finds a box of things from 2012 marked Camp Motega . She looks through it and comes across the files of the group of
friends , from Andi ( Rebecca Liddiard ) to Talvinder to Dawn and the rest . And then we see Wren . Outside the killer , covered in blood , arrives on
snowmobile . He runs Mark down hard . Then he puts a couple bullets into Renée as she runs away . She does n't make it very far . The killer takes the file from
her , then we hear the sounds of him running her over , the wet sounds of the blood , her last scream . 15 7 `` Dawn of the Dead '' Felipe Rodriguez Amanda
Fahey October 17 , 2017 ( 2017 - 10 - 17 ) Five years ago , Talvinder ( Melinda Shankar ) and Dawn ( Paula Brancati ) are close .
</item 4>

<item 5>
Slasher (TV series)
Super Channel aired the show 's Canadian premiere on April 1 , 2016 . The series first season , which centered on a mysterious figure billed as `` The
Executioner '' terrorizing the fictional town of Waterbury , Canada , was filmed between July and October 2015 in Sudbury , Parry Sound , and Sault Ste . Marie
, Ontario . On May 1 , 2017 , Slasher began filming a second season in Orangeville , Ontario , Canada . The licensing rights for the second season was acquired
by Netflix . The season was released as a `` Netflix Original '' title in various countries on October 17 , 2017 . The second season titled Slasher : Guilty
Party is centered on a group of former summer camp counselors who return to an isolated campground in order to bury their sins of the past , before being
targeted , one by one , by an unknown killer .
</item 5>

<item 6>
Slasher (TV series)
However , Netflix acquired the rights to the second season . The second season was released via Netflix on October 17 , 2017 . Reception ( edit ) Slasher has
received positive reviews . Zap2it called the series `` a whole lot of fun '' and `` something for everyone , '' praising the series ' anthology nature , its
cast of characters , storyline , plot twists , bloody violence , and even the series - within - the - series Falcon Husbandry ( shown as a favorite of Robin and
Justin 's in Episode 2 ) . Bloody Disgusting awarded the show four skulls out of five , praising Katie McGrath as a great `` protagonist and possible final girl
'' and the series ' decision to feature an adult cast , rather than teenagers , with well - developed characters and a `` decidedly classic '' presentation . On
the occasion of Slasher 's Super Channel premiere , The Globe and Mail 's John Doyle , while remarking that it `` is no masterpiece of horror , nor was it meant
to be , '' called the show `` very well - crafted , '' praising its `` exceptional cast '' and tight pacing , and noting fans of gory horror will appreciate its
bloody scenes .
</item 6>

<item 7>
Slasher (TV series)
of seasons No. of episodes 16 ( list of episodes ) Production Executive producer ( s ) Aaron Martin Greg Phillips Jonathan Ford Christina Jennings Scott Garvie
Location ( s ) Ontario , Canada Editor ( s ) Erin Deck Camera setup Single - camera Running time 46 - 53 minutes Production company ( s ) Shaftesbury Films
Super Channel ( season 1 ) TVA Group ( season 2 ) Distributor Content Media Corporation Release Original network Super Channel ( Canada , season 1 ) Chiller (
USA , season 1 ) Netflix ( season 2 ) Original release March 4 , 2016 ( 2016 - 03 - 04 ) -- present External links Website www.netflix.com/title/80105452
Slasher is a Canadian television horror anthology series created by Aaron Martin . The first season , retroactively subtitled The Executioner , was produced in
association with the Canadian network Super Channel , Slasher was the first original series by U.S. TV channel Chiller , which premiered the series on Friday ,
March 4 , 2016 , at 9 : 00 pm EST . Super Channel aired the show 's Canadian premiere on April 1 , 2016 .
</item 7>

<item 8>
Slasher (TV series)
Contents ( hide ) 1 Background 2 Plot 2.1 Season 1 : The Executioner ( 2016 ) 2.2 Season 2 : Guilty Party ( 2017 ) 3 Cast and characters 3.1 Recurring cast
members 3.2 Season 1 : The Executioner 3.2. 1 Main 3.2. 2 Recurring 3.3 Season 2 : Guilty Party 4 Episodes 4.1 Season 1 : The Executioner ( 2016 ) 4.2 Season 2
: Guilty Party ( 2017 ) 5 Development and production 6 Reception 6.1 Awards and accolades 7 International broadcast 8 References 9 External links Background (
edit ) Slasher employs a season - long anthology format , with an overarching mystery storyline that will be resolved upon the season 's conclusion .
</item 8>

<item 9>
Slasher (TV series)
The Futon Critic . July 28 , 2016 . Retrieved March 6 , 2016 . ^ Jump up to : `` Lights , camera , action ... ' Slasher ' TV series begins filming in
Orangeville '' . Orangeville Banner . May 1 , 2017 . Retrieved May 2 , 2017 . ^ Jump up to : `` Slasher returns for a second season '' . Playback Online . May 9
, 2017 . Retrieved September 29 , 2017 . Jump up ^ Moore , Kasey ( September 20 , 2017 ) . `` October 2017 New Netflix Releases '' . WhatsonNetlix . Retrieved
September 20 , 2017 . Jump up ^ Urqyhart - White , Alaina ( October 17 , 2017 ) . `` Is ' Slasher 2 : Guilty Party ' A True Story ? The Netflix Series Honors
Some Legendary Horror Classics '' . Bustle . Retrieved October 18 , 2017 . ^ Jump up to : Patrick Hipes .
</item 9>

<item 10>
Slasher (TV series)
Season 2 : Guilty Party ( 2017 ) ( edit ) Slasher 's 8 - episode second season centers around a horrific secret that a group of former summer camp counselors
have buried long ago . Due to a changing circumstance , they must return to their resort in the dead of winter to retrieve the body of Talvinder , whom they
murdered while they were camp counsellors , five years earlier . They get surprised when they ca n't find the body at the campsite . Later , the group start
dying one by one at the hands of a mysterious person wearing a parka , which also alerts the second group of counselors at the resort . Eventually , it 's
revealed that Judith is the killer , and another character , Wren , is actually Owen `` Wren '' Turnbull , her son who committed suicide after being framed for
Talvinder 's murder , and is a figment of Judith 's imagination . Owen wrote a letter to his mother , asking her to get justice for him before hanging himself .
</item 10>
=== END ITEM id=e99e8708425e3616 ===

=== ITEM id=3bfb9492472f6e96 ===
Gold sentences and facts:
Sentence 0: A noteworthy example of a trabeated system is in Volubilis , from the Roman era , where one side of the Decumanus Maximus is lined with trabeated elements , while the opposite side of the roadway is designed in arched style .
  Fact 0.0: A noteworthy example of a trabeated system is in Volubilis.
  Fact 0.1: The Volubilis trabeated example is from the Roman era.
  Fact 0.2: In Volubilis, one side of the Decumanus Maximus is lined with trabeated elements.
  Fact 0.3: In Volubilis, the opposite side of the roadway is designed in arched style.

Retrieved items:
<item 1>
Florence Cathedral
A modern understanding of physical laws and the mathematical tools for calculating stresses were centuries in the future . Brunelleschi , like all cathedral
builders , had to rely on intuition and whatever he could learn from the large scale models he built . To lift 37,000 tons of material , including over 4
million bricks , he invented hoisting machines and lewissons for hoisting large stones . These specially designed machines and his structural innovations were
Brunelleschi 's chief contribution to architecture . Although he was executing an aesthetic plan made half a century earlier , it is his name , rather than Neri
's , that is commonly associated with the dome . Brunelleschi 's ability to crown the dome with a lantern was questioned and he had to undergo another
competition , even though there had been evidence that Brunelleschi had been working on a design for a lantern for the upper part of the dome . The evidence is
shown in the curvature , which was made steeper than the original model . He was declared the winner over his competitors Lorenzo Ghiberti and Antonio Ciaccheri
.
</item 1>

<item 2>
Graph query row:
construction: Post and lintel construction
relationship: RELATED_TO
example: Stonehenge
</item 2>

<item 3>
Bed
A mortise or slot is cut vertically in the bedpost . Pins are inserted horizontally in the bed post so that the pins perpendicularly intersect the mortise . For
example , if one looked in the mortise , one might see part of one horizontal pin at the bottom of the mortise and a part of a second pin toward the top of the
mortise . Hooks are installed at the end of the rail . Usually these hooks are part of a plate that is attached to the rail . The hooks then are inserted into
the bed post mortise and hook over the pins . Plate - and - hook fastener . Instead of pins inserted horizontally into the bedpost , an eye plate ( post plate )
is installed on the bedpost . The hooks are installed on the rail , either as surface mount or recessed . Depending on the hardware , the bedpost may require a
mortise in order to allow the hooks to fasten to the plate . This is also referred to as a keyhole fastener , especially if the connector is more of a `` plug
'' than a `` hook '' . Bed bolts ( `` through - bolts '' ) are a different means of a knock - down connection .
</item 3>

<item 4>
Romanesque art
The Gloucester candlestick , early 12th century The bronze Gloucester candlestick and the brass font of 1108 -- 17 now in Liège are superb examples , very
different in style , of metal casting . The former is highly intricate and energetic , drawing on manuscript painting , while the font shows the Mosan style at
its most classical and majestic . The bronze doors , a triumphal column and other fittings at Hildesheim Cathedral , the Gniezno Doors , and the doors of the
Basilica di San Zeno in Verona are other substantial survivals . The aquamanile , a container for water to wash with , appears to have been introduced to Europe
in the 11th century . Artisans often gave the pieces fantastic zoomorphic forms ; surviving examples are mostly in brass . Many wax impressions from impressive
seals survive on charters and documents , although Romanesque coins are generally not of great aesthetic interest . The Cloisters Cross is an unusually large
ivory crucifix , with complex carving including many figures of prophets and others , which has been attributed to one of the relatively few artists whose name
is known , Master Hugo , who also illuminated manuscripts .
</item 4>

<item 5>
Florence Cathedral
The rails were connected end - to - end with lead - glazed iron splices . The cross ties and rails were notched together and then covered with the bricks and
mortar of the inner dome . The cross ties of the bottom chain can be seen protruding from the drum at the base of the dome . The others are hidden . Each stone
chain was supposed to be reinforced with a standard iron chain made of interlocking links , but a magnetic survey conducted in the 1970s failed to detect any
evidence of iron chains , which if they exist are deeply embedded in the thick masonry walls . Brunelleschi also included vertical `` ribs '' set on the corners
of the octagon , curving towards the center point . The Ribs , 13 feet ( 4 meters ) deep , are supported by 16 concealed ribs radiating from center . The ribs
had slits to take beams that supported platforms , thus allowing the work to progress upward without the need for scaffolding . A circular masonry dome can be
built without supports , called centering , because each course of bricks is a horizontal arch that resists compression .
</item 5>

<item 6>
Post and lintel
Post and lintel - wikipedia Post and lintel Jump to : navigation , search Post and lintel construction of the World Heritage Monument site Airavatesvara Temple
, India Leinster House in Dublin retains columns under a pediment for aesthetic reasons ; the similar façade at the White House at least holds up a porch Timber
frame of a modern building under construction , also using trusses Stonehenge , an example of Neolithic architecture post and lintel construction . In
architecture , post and lintel ( also called prop and lintel or a trabeated system ) is a building system where strong horizontal elements are held up by strong
vertical elements with large spaces between them . This is usually used to hold up a roof , creating a largely open space beneath , for whatever use the
building is designed for . The horizontal elements are called by a variety of names including lintel , header , architrave or beam , and the supporting vertical
elements may be called columns , pillars , or posts . The use of wider elements at the top of the post , called capitals , to help spread the load , is common
to many traditions .
</item 6>

<item 7>
Romanesque art
If the Virgin Mary was the dedicatee of the church , she might replace Christ here . On the apse walls below would be saints and apostles , perhaps including
narrative scenes , for example of the saint to whom the church was dedicated . On the sanctuary arch were figures of apostles , prophets or the twenty - four ``
elders of the Apocalypse '' , looking in towards a bust of Christ , or his symbol the Lamb , at the top of the arch . The north wall of the nave would contain
narrative scenes from the Old Testament , and the south wall from the New Testament . On the rear west wall would be a Last Judgement , with an enthroned and
judging Christ at the top . The painted crypt of San Isidoro at León , Spain One of the most intact schemes to exist is that at Saint - Savin - sur - Gartempe
in France .
</item 7>

<item 8>
Romanesque art
In South - Western France , many have survived , with impressive examples at Saint - Pierre , Moissac , Souillac , and La Madeleine , Vézelay -- all daughter
houses of Cluny , with extensive other sculpture remaining in cloisters and other buildings . Nearby , Autun Cathedral has a Last Judgement of great rarity in
that it has uniquely been signed by its creator , Giselbertus . A feature of the figures in manuscript illumination is that they often occupy confined spaces
and are contorted to fit . The custom of artists to make the figure fit the available space lent itself to a facility in designing figures to ornament door
posts and lintels and other such architectural surfaces . The robes of painted figures were commonly treated in a flat and decorative style that bore little
resemblance to the weight and fall of actual cloth . This feature was also adapted for sculpture . Among the many examples that exist , one of the finest is the
figure of the Prophet Jeremiah from the pillar of the portal of the Abbey of Saint - Pierre , Moissac , France , from about 1130 .
</item 8>

<item 9>
Post and lintel
As with the Roman temple portico front and its descendents in later classical architecture , trabeated features were often retained in parts of buildings as an
aesthetic choice . The classical orders of Greek origin were in particular retained in buildings designed to impress , even though they usually had little or no
structural role . Contents ( hide ) 1 Lintel beams 2 Engineering 3 See also 4 Notes 5 References Lintel beams ( edit ) Further information : Beam ( structure )
In architecture , a post-and - lintel or trabeated system refers to the use of horizontal beams or lintels which are borne up by columns or posts . The name is
from the Latin trabs , beam ; influenced by trabeatus , clothed in the trabea , a ritual garment . A noteworthy example of a trabeated system is in Volubilis ,
from the Roman era , where one side of the Decumanus Maximus is lined with trabeated elements , while the opposite side of the roadway is designed in arched
style . In India the style was used originally for wooden construction , but later the technique was adopted for stone structures for decorated load - bearing
and purely ornamented non-structural purposes .
</item 9>

<item 10>
Romanesque art
Of all the many examples that occur on Romanesque portals , one of the most outstanding is that of the central figure of Christ at La Madeleine , Vezelay .
Another influence from Insular art are engaged and entwined animals , often used to superb effect in capitals ( as at Silos ) and sometimes on a column itself (
as at Moissac ) . Much of the treatment of paired , confronted and entwined animals in Romanesque decoration has similar Insular origins , as do animals whose
bodies tail into purely decorative shapes . ( Despite the adoption of Hiberno - Saxon traditions into Romanesque styles in England and on the continent , the
influence was primarily one - way . Irish art during this period remained isolated , developing a unique amalgam of native Irish and Viking styles which would
be slowly extinguished and replaced by mainstream Romanesque style in the early 13th century following the Anglo - Norman invasion of Ireland . ) Judas Iscariot
hangs himself , assisted by devils , always a favourite subject of carvers . Autun Cathedral Subject matter ( edit ) Most Romanesque sculpture is pictorial and
biblical in subject .
</item 10>

<item 11>
Post and lintel
The trabeated system is a fundamental principle of Neolithic architecture , Ancient Indian architecture , Ancient Greek architecture and Ancient Egyptian
architecture . Other trabeated styles are the Persian , Lycian , Japanese , traditional Chinese , and ancient Chinese architecture , especially in northern
China , and nearly all the Indian styles . The traditions are represented in North and Central America by Mayan architecture , and in South America by Inca
architecture . In all or most of these traditions , certainly in Greece and India , the earliest versions developed using wood , which were later translated
into stone for larger and grander buildings . Timber framing , also using trusses , remains common for smaller buildings such as houses to the modern day . The
biggest disadvantage to a post and lintel construction is the limited weight that can be held up , and the small distances required between the posts . Ancient
Roman architecture 's development of the arch allowed for much larger structures to be constructed . The arcuated system spreads larger loads more effectively ,
and replaced the post and lintel trabeated system in most larger buildings and structures , until the introduction of steel girder beams in the industrial era .
</item 11>

<item 12>
Post and lintel
A. Burnham ( 2007 ) Jump up ^ L. Sprague De Camp , Ancient Engineers : Technology & Invention from the Earliest Times to the Renaissance ( U.S.A. : Barnes and
Noble , 1993 edition ) , 35 . References ( edit ) Summerson , John , The Classical Language of Architecture , 1980 edition , Thames and Hudson World of Art
series , ISBN 0500201773 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Post_and_lintel&oldid=787548858 '' Categories : Architectural elements
Ancient Roman architectural elements Building Construction terminology Doors Windows Timber framing Structural system Talk Contents About Wikipedia فارسی
Gaeilge Edit links This page was last edited on 26 June 2017 , at 00 : 54 . Text is available under the Creative Commons Attribution - ShareAlike License ;
additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia
Foundation , Inc. , a non-profit organization . About Wikipedia
</item 12>

<item 13>
Florence Cathedral
The spreading problem was solved by a set of four internal horizontal stone and iron chains , serving as barrel hoops , embedded within the inner dome : one at
the top , one at the bottom , with the remaining two evenly spaced between them . A fifth chain , made of wood , was placed between the first and second of the
stone chains . Since the dome was octagonal rather than round , a simple chain , squeezing the dome like a barrel hoop , would have put all its pressure on the
eight corners of the dome . The chains needed to be rigid octagons , stiff enough to hold their shape , so as not to deform the dome as they held it together .
The Duomo viewed from the heights of Piazzale Michelangelo Each of Brunelleschi 's stone chains was built like an octagonal railroad track with parallel rails
and cross ties , all made of sandstone beams 43 centimetres ( 17 in ) in diameter and no more than 2.3 metres ( 7.5 ft ) long . The rails were connected end -
to - end with lead - glazed iron splices .
</item 13>

<item 14>
Romanesque art
A great variety of themes are found on capitals and include scenes of Creation and the Fall of Man , episodes from the life of Christ and those Old Testament
scenes which prefigure his Death and Resurrection , such as Jonah and the Whale and Daniel in the lions ' den . Many Nativity scenes occur , the theme of the
Three Kings being particularly popular . The cloisters of Santo Domingo de Silos Abbey in Northern Spain , and Moissac are fine examples surviving complete , as
are the relief sculptures on the many Tournai fonts found in churches in southern England , France and Belgium . A feature of some Romanesque churches is the
extensive sculptural scheme which covers the area surrounding the portal or , in some case , much of the facade . Angouleme Cathedral in France has a highly
elaborate scheme of sculpture set within the broad niches created by the arcading of the facade . In the Spanish region of Catalonia , an elaborate pictorial
scheme in low relief surrounds the door of the church of Santa Maria at Ripoll .
</item 14>

<item 15>
Stone Age
Kiva Standing stones megalith row Stonehenge Pyramid Dwellings Neolithic architecture British megalith architecture Nordic megalith architecture Burdei Cave
Cliff dwelling Dugout Hut Quiggly hole Jacal Longhouse Mud brick Mehrgarh Neolithic long house Pit - house Pueblitos Pueblo Rock shelter Blombos Cave Abri de la
Madeleine Sibudu Cave Stone roof Roundhouse Stilt house Alp pile dwellings Wattle and daub Water management Check dam Cistern Flush toilet Reservoir Water well
Other architecture Archaeological features Broch Burnt mound fulacht fiadh Causewayed enclosure Tor enclosure Circular enclosure Goseck Cursus Henge
Thornborough Oldest buildings Megalithic architectural elements Midden Timber circle Timber trackway Sweet Track Arts and culture Material goods Baskets
Beadwork Beds Chalcolithic Clothing / textiles timeline Cosmetics Glue Hides shoes Ötzi Jewelry amber use Mirrors Pottery Cardium Grooved ware Linear Jōmon
Unstan ware Sewing needle Weaving Wine Winery wine press Prehist Art Art of the Upper Paleolithic Art of the Middle Paleolithic Blombos Cave List of Stone Age
art Bird stone Bradshaw rock paintings Cairn
</item 15>

<item 16>
Post and lintel
See also ( edit ) Wikimedia Commons has media related to Post and Beam and Lintels . Architrave - structural lintel or beam resting on columns - pillars
Atalburu - Basque decorative lintel Dolmen - Neolithic megalithic tombs with structural stone lintels Dougong - traditional Chinese structural element I - beam
- steel lintels and beams Marriage stone - decorative lintel Timber framing - post and beam systems Structural design Opus caementicium Notes ( edit ) Jump up ^
Post and lintel is the main structural system in Northern China , the southern traditional timber buildings which use a column - and - tie structural system .
`` Structural Mechanism Of Southern Chinese Traditional Timber Frame Buildings '' SCIENCE CHINA Technological Sciences. 2011 , Vol 54 ( 7 )
http://www.redorbit.com/news/science/1112427956/structural-mechanism-of-southern-chinese-traditional-timber-frame-buildings/ Jump up ^ Summerson , 13 - 14 Jump
up ^ Summerson , 19 - 21 Jump up ^ C. Michael Hogan , Volubilis , Megalithic Portal , ed .
</item 16>

<item 17>
Macedonia (ancient kingdom)
Left , fragments of ancient Macedonian painted roof tiles ( raking , simas , pan-tiles ) , Archaeological Museum of Pella , Greece . Right , the Ionic capital
of a pilaster from the palace at Pella , Archaeological Museum of Pella . Macedonian architecture , although utilizing a mixture of different forms and styles
from the rest of Greece , did not represent a unique or diverging style from other ancient Greek architecture . Among the classical orders , Macedonian
architects favored the Ionic order , especially in the peristyle courtyards of private homes . There are several surviving examples , albeit in ruins , of
Macedonian palatial architecture , including a palace at the site of the capital Pella , the summer residence of Vergina near the old capital Aigeiai , and the
royal residence at Demetrias near modern Volos .
</item 17>

<item 18>
Post and lintel
Engineering ( edit ) Post and lintel construction is one of four ancient structural methods of building , the others being the corbel , arch - and - vault , and
truss . There are two main force vectors acting upon the post and lintel system : weight carrying compression at the joint between lintel and post , and tension
induced by deformation of self - weight and the load above between the posts . The two posts are under compression from the weight of the lintel ( or beam )
above . The lintel will deform by sagging in the middle because the underside is under tension and the topside is under compression . See also ( edit )
Wikimedia Commons has media related to Post and Beam and Lintels .
</item 18>

<item 19>
Romanesque art
During the 11th and 12th centuries , figurative sculpture strongly revived , and architectural reliefs are a hallmark of the later Romanesque period . Sources
and style ( edit ) Figurative sculpture was based on two other sources in particular , manuscript illumination and small - scale sculpture in ivory and metal .
The extensive friezes sculpted on Armenian and Syriac churches have been proposed as another likely influence . These sources together produced a distinct style
which can be recognised across Europe , although the most spectacular sculptural projects are concentrated in South - Western France , Northern Spain and Italy
. Man and confronted animals , Cahors Cathedral Images that occurred in metalwork were frequently embossed . The resultant surface had two main planes and
details that were usually incised . This treatment was adapted to stone carving and is seen particularly in the tympanum above the portal , where the imagery of
Christ in Majesty with the symbols of the Four Evangelists is drawn directly from the gilt covers of medieval Gospel Books . This style of doorway occurs in
many places and continued into the Gothic period . A rare survival in England is that of the `` Prior 's Door '' at Ely Cathedral .
</item 19>

<item 20>
Stone Age
Due to the increased need to harvest and process plants , ground stone and polished stone artifacts became much more widespread , including tools for grinding ,
cutting , and chopping . Skara Brae located on Orkney island off Scotland is one of Europe 's best examples of a Neolithic village . The community contains
stone beds , shelves and even an indoor toilet linked to a stream . The first large - scale constructions were built , including settlement towers and walls ,
e.g. , Jericho and ceremonial sites , e.g. : Stonehenge . The Ġgantija temples of Gozo in the Maltese archipelago are the oldest surviving free standing
structures in the world , erected c. 3600 -- 2500 BCE . The earliest evidence for established trade exists in the Neolithic with newly settled people importing
exotic goods over distances of many hundreds of miles . These facts show that there were sufficient resources and co-operation to enable large groups to work on
these projects . To what extent this was a basis for the development of elites and social hierarchies is a matter of ongoing debate .
</item 20>
=== END ITEM id=3bfb9492472f6e96 ===
