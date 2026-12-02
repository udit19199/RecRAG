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

=== ITEM id=4bc521fdedf24a28 ===
Gold sentences and facts:
Sentence 0: The provisions relating to the right to property were changed a number of times . The Forty - Fourth Amendment of 1978 deleted the right to property from the list of fundamental rights A new provision , Article 300 - A , was added to the constitution , which provided that `` no person shall be deprived of his property save by authority of law '' . Thus if a legislature makes a law depriving a person of his property , there would be no obligation on the part of the State to pay anything as compensation . The aggrieved person shall have no right to move the court under Article 32 . Thus , the right to property is no longer a fundamental right , though it is still a constitutional right . If the government appears to have acted unfairly , the action can be challenged in a court of law by aggrieved citizens .
  Fact 0.0: The provisions relating to the right to property were changed a number of times.
  Fact 0.1: The Forty-Fourth Amendment of 1978 deleted the right to property from the list of fundamental rights.
  Fact 0.2: A new provision, Article 300-A, was added to the constitution.
  Fact 0.3: Article 300-A provides that no person shall be deprived of his property save by authority of law.
  Fact 0.4: If a legislature makes a law depriving a person of his property, the State has no obligation to pay anything as compensation.
  Fact 0.5: An aggrieved person shall have no right to move the court under Article 32 in that case.
  Fact 0.6: The right to property is no longer a fundamental right.
  Fact 0.7: The right to property is still a constitutional right.
  Fact 0.8: If the government appears to have acted unfairly, the action can be challenged in a court of law by aggrieved citizens.

Retrieved items:
<item 1>
Fundamental rights in India
A State run institution can not be impart education that is pro-religion . Also , nothing in this article shall affect the operation of any existing law or
prevent the State from making any further law regulating or restricting any economic , financial , political or other secular activity that may be associated
with religious practice , or providing for social welfare and reform . Right to life ( edit ) The constitution guarantees the right to life and personal liberty
, which in turn cites specific provisions in which these rights are applied and enforced : Protection with respect to conviction for offences is guaranteed in
the right to life and personal liberty . According to Article 20 , no one can be awarded punishment which is more than what the law of the land prescribes at
that time . This legal axiom is based on the principle that no criminal law can be made retrospective , that is , for an act to become an offence , the
essential condition is that it should have been an offence legally at the time of committing it . Moreover , no person accused of any offence shall be compelled
to be a witness against himself .
</item 1>

<item 2>
Fundamental rights in India
The right to constitutional remedies is present for enforcement of Fundamental Rights . The right to privacy is an intrinsic part of Article 21 that protects
life and liberty of the citizens . Fundamental rights for Indians have also been aimed at overturning the inequalities of pre-independence social practices .
Specifically , they have also been used to abolish untouchability and thus prohibit discrimination on the grounds of religion , race , caste , sex , or place of
birth . They also forbid trafficking of human beings and forced labour ( a crime ) . They also protect cultural and educational rights of religious and
linguistic minorities by allowing them to preserve their languages and also establish and administer their own education institutions . They are covered in Part
III ( Articles 12 to 35 ) of Indian constitution .
</item 2>

<item 3>
Fundamental rights in India
The provisions relating to the right to property were changed a number of times . The Forty - Fourth Amendment of 1978 deleted the right to property from the
list of fundamental rights A new provision , Article 300 - A , was added to the constitution , which provided that `` no person shall be deprived of his
property save by authority of law '' . Thus if a legislature makes a law depriving a person of his property , there would be no obligation on the part of the
State to pay anything as compensation . The aggrieved person shall have no right to move the court under Article 32 . Thus , the right to property is no longer
a fundamental right , though it is still a constitutional right . If the government appears to have acted unfairly , the action can be challenged in a court of
law by aggrieved citizens . The liberalisation of the economy and the government 's initiative to set up special economic zones has led to many protests by
farmers and have led to calls for the reinstatement of the fundamental right to private property .
</item 3>

<item 4>
Fundamental rights in India
Article 1 of Part 1 of the Indian constitution , defines India ( Bharat ) as union of states . In nutshell , India is its people not its land as enshrined in
its constitution . Since speedy trial is not the constitutional right of the citizens , the cases involving violations of fundamental rights take inordinate
time for resolution by the Supreme Court which is against the legal maxim ' justice delayed is justice denied ' . Amendments ( edit ) Changes to the fundamental
rights require a constitutional amendment , which has to be passed by a special majority of both houses of Parliament . This means that an amendment requires
the approval of two - thirds of the members present and voting . However , the number of members voting in support of the amendment shall not be less than the
simple majority of the total members of a house -- whether the Lok Sabha or Rajya Sabha . Fundamental rights not sacrosanct ( edit ) While deciding the
Golaknath case in February 1967 , Supreme Court ruled that the Parliament has no power to curtail the fundamental rights .
</item 4>

<item 5>
Fundamental rights in India
Right to Privacy ( edit ) The right to privacy is protected as an intrinsic part of the right to life and personal liberty under Article 21 and as a part of the
freedoms guaranteed by Part III of the Constitution . It protects the inner sphere of the individual from interference from both State , and non-State actors
and allows the individuals to make autonomous life choices . On 24 August 2017 the Supreme Court ruled that : `` Right to Privacy is an integral part of Right
to Life and Personal Liberty guaranteed in Article 21 of the Constitution , '' -- Supreme Court Critical analysis ( edit ) The fundamental rights have been
revised for many reasons . Political groups have demanded that the right to work , the right to economic assistance in case of unemployment , old age , and
similar rights be enshrined as constitutional guarantees to address issues of poverty and economic insecurity , though these provisions have been enshrined in
the Directive Principles of state policy . The right to freedom and personal liberty has a number of limiting clauses , and thus have been criticised for
failing to check the sanctioning of powers often deemed `` excessive '' . There is also the provision of preventive detention and suspension of fundamental
rights in times of Emergency .
</item 5>

<item 6>
Fundamental rights in India
Abolition of Titles : Article 18 of the constitution prohibits the State from conferring any titles . `` Citizens of India can not accept titles from a foreign
State . The British government had created an aristocratic class known as Rai Bahadurs and Khan Bahadurs in India -- these titles were also abolished . However
, Military and academic distinctions can be conferred on the citizens of India . The awards of Bharat Ratna and Padma Vibhushan can not be used by the recipient
as a title and do not , accordingly , come within the constitutional prohibition '' . The Supreme Court , on 15 December 1995 , upheld the validity of such
awards . Right to freedom ( edit ) The Constitution of India contains the right to freedom , given in articles 19 , 20 , 21 , 21A , and 22 , and with the view
of guaranteeing individual rights that were considered vital by the framers of the constitution . It is a cluster of four main laws .
</item 6>

<item 7>
Fundamental rights in India
Freedom to reside and settle in any part of the territory of India , subject to reasonable restrictions by the State in the interest of the general public or
for the protection of the scheduled tribes because certain safeguards as are envisaged here seem to be justified to protect indigenous and tribal peoples from
exploitation and coercion . Article 370 restricts citizens from other Indian states and Kashmiri women who marry men from other states from purchasing land or
property in Jammu & Kashmir . Freedom to practice any profession or to carry on any occupation , trade or business on which the State may impose reasonable
restrictions in the interest of the general public . Thus , there is no right to carry on a business which is dangerous or immoral . Also , professional or
technical qualifications may be prescribed for practising any profession or carrying on any trade . Article 21A gives education to all children of the age of
six to fourteen years in such manner as the State may , by law , determine . The constitution also imposes restrictions on these rights . The government
restricts these freedoms in the interest of the independence , sovereignty and integrity of India . In the interest of morality and public order , the
government can also impose restrictions .
</item 7>

<item 8>
Fundamental rights in India
The six fundamental rights recognised by the Indian constitution are the right to equality , right to freedom , right against exploitation , right to freedom of
religion , cultural and educational rights , right to constitutional remedies and right to privacy . The right to equality includes equality before law ,
prohibition of discrimination on grounds of religion , race , caste , gender or place of birth , and equality of opportunity in matters of employment ,
abolition of untouchability and abolition of titles . The right to freedom includes freedom of speech and expression , assembly , association or union or
cooperatives , movement , residence , and right to practice any profession or occupation , right to life and liberty , protection in respect to conviction in
offences and protection against arrest and detention in certain cases . The right against exploitation prohibits all forms of forced labour , child labour and
trafficking of human beings . The right to freedom of religion includes freedom of conscience and free profession , practice , and propagation of religion ,
freedom to manage religious affairs , freedom from certain taxes and freedom from religious instructions in certain educational institutes . Cultural and
educational rights preserve the right of any section of citizens to conserve their culture , language or script , and right of minorities to establish and
administer educational institutions of their choice .
</item 8>

<item 9>
Fundamental rights in India
They are covered in Part III ( Articles 12 to 35 ) of Indian constitution . Contents ( hide ) 1 Genesis 2 Significance and characteristics 3 Right to equality 4
Right to freedom 5 Right against exploitation 6 Right to freedom of religion 7 Right to life 8 Cultural and Educational rights 9 Right to constitutional
remedies 10 Right to Privacy 11 Critical analysis 12 Amendments 13 Fundamental rights not sacrosanct 13.1 Validity of Article 31B 13.2 Amendment to Article 31C
13.3 Right to property 13.4 Right to education 14 See also 15 References 16 Footnotes Genesis ( edit ) The development of constitutionally guaranteed
fundamental human rights in India was inspired by historical examples such as England 's Bill of Rights ( 1689 ) , the United States Bill of Rights ( approved
on 17 September 1787 , final ratification on 15 December 1791 ) and France 's Declaration of the Rights of Man ( created during the revolution of 1789 , and
ratified on 26 August 1789 ) .
</item 9>

<item 10>
Fundamental rights in India
These fundamental rights help not only in protection but also the prevention of gross violations of human rights . They emphasise on the fundamental unity of
India by guaranteeing to all citizens the access and use of the same facilities , irrespective of background . Some fundamental rights apply for persons of any
nationality whereas others are available only to the citizens of India . The right to life and personal liberty is available to all people and so is the right
to freedom of religion . On the other hand , freedoms of speech and expression and freedom to reside and settle in any part of the country are reserved to
citizens alone , including non-resident Indian citizens . The right to equality in matters of public employment can not be conferred to overseas citizens of
India . Fundamental rights primarily protect individuals from any arbitrary state actions , but some rights are enforceable against individuals . For instance ,
the Constitution abolishes untouchability and also prohibits begar . These provisions act as a check both on state action as well as the action of private
individuals . However , these rights are not absolute or uncontrolled and are subject to reasonable restrictions as necessary for the protection of general
welfare . They can also be selectively curtailed .
</item 10>

<item 11>
Fundamental rights in India
In 2007 , Supreme Court ruled that there could not be any blanket immunity from judicial review for the laws inserted in the Ninth Schedule . Apex court also
stated it shall examine laws included in the Ninth Schedule after 1973 for any incompatibility with the basic structure doctrine . Amendment to Article 31C (
edit ) Section 4 of the 42nd Amendment , had changed Article 31C of the constitution to accord precedence to the Directive Principles ( earlier applicable only
to clauses b & c of Article 39 ) over the fundamental rights of individuals . In Minerva Mills v. Union of India case , supreme court ruled that the amendment
to the Article 31C is not valid and ultra vires . Right to property ( edit ) The Constitution originally provided for the right to property under Articles 19
and 31 . Article 19 guaranteed to all citizens the right to acquire , hold and dispose of property . Article 31 provided that `` no person shall be deprived of
his property save by authority of law . '' It also provided that compensation would be paid to a person whose property has been taken for public purposes .
</item 11>

<item 12>
Fundamental rights in India
Jump up ^ Sovereign means possessing supreme or ultimate power . `` in modern democracies the people 's will is in theory sovereign '' synonyms : supreme ,
absolute , unlimited , unrestricted , unrestrained , unbounded , boundless , infinite , ultimate , total , unconditional , full , utter , paramount ; principal
, chief , dominant , predominant Jump up ^ `` What causes judicial delay ? Judgements diluting time frames in Code of Civil Procedure worsen the problem of
adjournments '' . Retrieved 13 September 2017 . Jump up ^ `` Paras 316 and 317 of Kesavananda Bharati v. State of Kerala , ( AIR 1973 SC 1461 ) '' . 1973 .
Retrieved 21 October 2016 . Jump up ^ `` IX Schedule laws open to review '' . 2007 . Retrieved 21 October 2017 . Jump up ^ 44th Amendment Act , 1978 . Jump up ^
Mahapatra , Dhananjay ( 28 February 2009 ) . `` Should right to property return ? '' . The Times of India . Retrieved 8 July 2010 .
</item 12>

<item 13>
Fundamental rights in India
It is the principal foundation of all other rights and liberties , and guarantees the following : Equality before law : Article 14 of the constitution
guarantees that all people shall be equally protected by the laws of the country . It means that the State will treat people in the same circumstances alike .
This article also means that individuals , whether citizens of India or otherwise shall be treated differently if the circumstances are different . Social
equality and equal access to public areas : Article 15 of the constitution states that no person shall be discriminated on the basis of religion , race , caste
, sex or place of birth . Every person shall have equal access to public places like public parks , museums , wells , bathing ghats and temples etc . However ,
the State may make any special provision for women and children . Special provisions may be made for the advancements of any socially or educationally backward
class or scheduled castes or scheduled tribes . Equality in matters of public employment : Article 16 of the constitution lays down that the State can not
discriminate against anyone in the matters of employment . All citizens can apply for government jobs . There are some exceptions .
</item 13>

<item 14>
Fundamental rights in India
Even an unaided minority institution ought not to ignore the merit of the students for admission . Right to constitutional remedies ( edit ) Right to
constitutional remedies ( Article 32 to 35 ) empowers the citizens to move to a court of law in case of any denial of the fundamental rights . For instance , in
case of imprisonment , any citizen can ask the court to see if it is according to the provisions of the law of the country by lodging a PIL . If the court finds
that it is not , the person will have to be freed . This procedure of asking the courts to preserve or safeguard the citizens ' fundamental rights can be done
in various ways . The courts can issue various kinds of writs . These writs are habeas corpus , mandamus , prohibition , quo warranto and certiorari . Dr. B.R.
Ambedkar rightly declared Right to constitutional remedies as `` the heart and soul '' of Indian constitution . When a national or state emergency is declared ,
this right is suspended by the central government . Article 32 is also called citizens right to protect and defend the constitution as it can be used by the
citizens to enforce the constitution through the judiciary .
</item 14>

<item 15>
Fundamental rights in India
. The Times of India . Retrieved 8 July 2010 . Jump up ^ `` Court rejects plea to make property a fundamental right '' . The Hindu . Chennai , India . 19
October 2010 . Jump up ^ `` Education is now a fundamental right of every child '' . Hindustan Times . 1 April 2010 . Archived from the original on 9 July 2010
. Retrieved 8 July 2010 . Footnotes ( edit ) Links to related articles ( hide ) Government of India Constitution Constitution Fundamental Rights , Directive
Principles and Fundamental Duties Federalism ( Union List State List Concurrent List ) Executive Union Government Prime Minister ( list ) Cabinet Ministers
President ( list ) Vice President ( list ) Civil Services All India Services ( IAS IFS / IFoS IPS ) Cabinet Secretary Secretaries ( Defence Finance Foreign Home
) State governments Chief Minister ( list ) Chief Secretary Governors ( list ) Legislative Parliament Lok Sabha ( Speaker ) Rajya Sabha ( Chairman ) Vidhan
Sabha Vidhan Parishad Leader of the Opposition Judiciary Supreme Court ( Chief Justice ) High Courts District Courts Retrieved from ``
https://en.wikipedia.org/w/index.
</item 15>

<item 16>
Fundamental rights in India
( 2005 ) , Indian History , World Developments and Civics , pg . A-24 Jump up ^ Basu , Durga Das ( 1988 ) . Shorter Constitution of India . New Delhi : Prentice
Hall of India . Basu , Durga Das ( 1993 ) . Introduction to the Constitution of India . New Delhi : Prentice Hall of India . Jump up ^ Democratic Politics Class
9 . NCERT . Jump up ^ `` Article 19 in The Constitution Of India 1949 '' . Indiankanoon.org . Retrieved 2015 - 05 - 29 . Jump up ^ Pylee , M.V. ( 1999 ) . India
's Constitution . New Delhi : S. Chand and Company . ISBN 81 - 219 - 1907 - X . Jump up ^ Vasudha Dhagamwar ( 4 May 2004 ) . `` The price of a Bill '' .
Retrieved 24 March 2009 . Jump up ^ `` Home : Central Information Commission ( CIC ) Online '' .
</item 16>

<item 17>
Fundamental rights in India
It also includes all local or other authorities such as Municipal Corporations , Municipal Boards , District Boards , Panchayats etc . To avoid confusion with
the term states and territories of India , State ( encompassing all the authorities in India ) has been capitalised and the term state ( referring to the state
governments ) is in lowercase . Jump up ^ Laski , Harold Joseph ( 1930 ) . Liberty in the Modern State . New York and London : Harpers and Brothers . Jump up ^
`` Bodhisattwa Gautam vs. Subhra Chakraborty ; 1995 ICHRL 69 '' . www.worldlii.org , World Legal Information Institute . Retrieved 2006 - 05 - 25 . This was the
case where Public interest litigation was introduced ( date of ruling 15 December 1995 ) . Jump up ^ Tayal , B.B. & Jacob , A. ( 2005 ) , Indian History , World
Developments and Civics , pg . A-25 ^ Jump up to : `` Citizenship ( Amendment ) Bill , 2003 '' ( PDF ) .
</item 17>

<item 18>
Fundamental rights in India
72 ∙ 73 ∙ 74 ∙ 75 ∙ 76 ∙ 77 ∙ 78 ∙ 79 ∙ 80 ∙ 81 ∙ 82 ∙ 83 ∙ 84 ∙ 85 ∙ 86 ∙ 87 ∙ 88 ∙ 89 ∙ 90 ∙ 91 ∙ 92 ∙ 93 ∙ 94 ∙ 95 ∙ 96 ∙ 97 ∙ 98 ∙ 99 ∙ 100 ∙ 101 Related
topics ( show ) Union List State List Concurrent List Basic structure doctrine Uniform civil code Fundamental Rights are the basic rights of the people and the
charter of rights contained in Part III ( Article 12 to 35 ) of Constitution of India . It guarantees civil liberties such that all Indians can lead their lives
in peace and harmony as citizens of India .
</item 18>

<item 19>
Fundamental rights in India
^ Jump up to : 86th Amendment Act , 2002 . Jump up ^ right to education bill Archived 26 June 2009 at the Wayback Machine ... Jump up ^ `` Justice KS Puttaswamy
v. Union of India '' ( PDF ) . ^ Jump up to : Tayal , B.B. & Jacob , A. ( 2005 ) , Indian History , World Developments and Civics , pg . A-33 Jump up ^
Constitution of India - Part IV Article 41 Directive Principles of State Policy . Jump up ^ Senior Inspector justifies lathi - charge during the 2006 Indian
anti-reservation protests Jump up ^ Lathi Charge in Mumbai during the 2006 Indian anti-reservation protests Jump up ^ `` Child labour in India '' . Archived
from the original on 12 July 2014 . Retrieved 27 June 2006 . Jump up ^ https://www.transparency.org/cpi2014/results Jump up ^ Index of perception of corruption
, published by Transparency International . Jump up ^ Sovereign means possessing supreme or ultimate power .
</item 19>

<item 20>
Fundamental rights in India
These include individual rights common to most liberal democracies , such as equality before law freedom of speech and expression , religious and cultural
freedom and peaceful assembly , freedom to practice religion , and the right to constitutional remedies for the protection of civil rights by means of writs
such as habeas corpus , Mandamus , Prohibition , Certiorari and Quo Warranto . Violation of these rights result in punishments as prescribed in the Indian Penal
Code or other special laws , subject to discretion of the judiciary . The Fundamental Rights are defined as basic human freedoms that every Indian citizen has
the right to enjoy for a proper and harmonious development of personality . These rights universally apply to all citizens , irrespective of race , place of
birth , religion , caste or gender . Though the rights conferred by the constitution other than fundamental rights are equally valid and their enforcement in
case of violation shall be secured from the judiciary in a time consuming legal process . However , in case of fundamental rights violation , Supreme court of
India can be approached directly for ultimate justice per Article 32 . The Rights have their origins in many sources , including England 's Bill of Rights , the
United States Bill of Rights and France 's Declaration of the Rights of Man .
</item 20>
=== END ITEM id=4bc521fdedf24a28 ===

=== ITEM id=d524fb2c7ba3dfc2 ===
Gold sentences and facts:
Sentence 0: The small intestine or small bowel is the part of the gastrointestinal tract between the stomach and the large intestine , and is where most of the end absorption of food takes place . The small intestine has three distinct regions -- the duodenum , jejunum , and ileum . The duodenum is the shortest part of the small intestine and is where preparation for absorption begins . It also receives bile and pancreatic juice through the pancreatic duct , controlled by the sphincter of Oddi . The primary function of the small intestine is the absorption of nutrients and minerals from food , using small finger - like protrusions called villi .
  Fact 0.0: The small intestine is also called the small bowel.
  Fact 0.1: The small intestine is the part of the gastrointestinal tract between the stomach and the large intestine.
  Fact 0.2: Most of the end absorption of food takes place in the small intestine.
  Fact 0.3: The small intestine has three distinct regions.
  Fact 0.4: The three regions of the small intestine are the duodenum, jejunum, and ileum.
  Fact 0.5: The duodenum is the shortest part of the small intestine.
  Fact 0.6: Preparation for absorption begins in the duodenum.
  Fact 0.7: The duodenum receives bile through the pancreatic duct.
  Fact 0.8: The duodenum receives pancreatic juice through the pancreatic duct.
  Fact 0.9: The flow of bile and pancreatic juice into the duodenum is controlled by the sphincter of Oddi.
  Fact 0.10: The primary function of the small intestine is the absorption of nutrients and minerals from food.
  Fact 0.11: The small intestine uses small finger-like protrusions called villi for absorption.

Retrieved items:
<item 1>
Small intestine
This is because the cellulose is made out of beta - glucose , making the inter-monosaccharidal bindings different from the ones present in starch , which
consists of alpha - glucose . Humans lack the enzyme for splitting the beta - glucose - bonds , something reserved for herbivores and bacteria from the large
intestine . Absorption ( edit ) Digested food is now able to pass into the blood vessels in the wall of the intestine through either diffusion or active
transport . The small intestine is the site where most of the nutrients from ingested food are absorbed . The inner wall , or mucosa , of the small intestine is
lined with simple columnar epithelial tissue . Structurally , the mucosa is covered in wrinkles or folds called plicae circulares , which are considered
permanent features in the wall of the organ . They are distinct from rugae which are considered non-permanent or temporary allowing for distention and
contraction . From the plicae circulares project microscopic finger - like pieces of tissue called villi ( Latin for `` shaggy hair '' ) . The individual
epithelial cells also have finger - like projections known as microvilli .
</item 1>

<item 2>
Human digestive system
Chyle is then transported through the lymphatic system to the rest of the body . The suspensory muscle marks the end of the duodenum and the division between
the upper gastrointestinal tract and the lower GI tract . The digestive tract continues as the jejunum which continues as the ileum . The jejunum , the
midsection of the small intestine contains circular folds , flaps of doubled mucosal membrane which partially encircle and sometimes completely encircle the
lumen of the intestine . These folds together with villi serve to increase the surface area of the jejunum enabling an increased absorption of digested sugars ,
amino acids and fatty acids into the bloodstream . The circular folds also slow the passage of food giving more time for nutrients to be absorbed . The last
part of the small intestine is the ileum . This also contains villi and vitamin B12 ; bile acids and any residue nutrients are absorbed here . When the chyme is
exhausted of its nutrients the remaining waste material changes into the semi-solids called feces , which pass to the large intestine , where bacteria in the
gut flora further break down residual proteins and starches .
</item 2>

<item 3>
Human digestive system
This breaks down fats to some degree though is not as efficient as the pancreatic lipase . The pylorus , the lowest section of the stomach which attaches to the
duodenum via the pyloric canal , contains countless glands which secrete digestive enzymes including gastrin . After an hour or two , a thick semi-liquid called
chyme is produced . When the pyloric sphincter , or valve opens , chyme enters the duodenum where it mixes further with digestive enzymes from the pancreas ,
and then passes through the small intestine , where digestion continues . When the chyme is fully digested , it is absorbed into the blood . 95 % of absorption
of nutrients occurs in the small intestine . Water and minerals are reabsorbed back into the blood in the colon of the large intestine , where the environment
is slightly acidic . Some vitamins , such as biotin and vitamin K produced by bacteria in the gut flora of the colon are also absorbed . The parietal cells in
the fundus of the stomach , produce a glycoprotein called intrinsic factor which is essential for the absorption of vitamin B12 .
</item 3>

<item 4>
Small intestine
Water is absorbed by osmosis and lipids by passive diffusion throughout the small intestine . Sodium bicarbonate is absorbed by active transport and glucose and
amino acid co-transport Fructose is absorbed by facilitated diffusion . Immunological ( edit ) The small intestine supports the body 's immune system . The
presence of gut flora appears to contribute positively to the host 's immune system . Peyer 's patches , located within the ileum of the small intestine , are
an important part of the digestive tract 's local immune system . They are part of the lymphatic system , and provide a site for antigens from potentially
harmful bacteria or other microorganisms in the digestive tract to be sampled , and subsequently presented to the immune system . Gene and protein expression (
edit ) Further information : Bioinformatics § Gene and protein expression About 20,000 protein coding genes are expressed in human cells and 70 % of these genes
are expressed in the normal duodenum . Some 300 of these genes are more specifically expressed in the duodenum with very few genes expressed only in the small
intestine .
</item 4>

<item 5>
Human digestive system
Most of the digestion of food takes place in the small intestine . Water and some minerals are reabsorbed back into the blood in the colon of the large
intestine . The waste products of digestion ( feces ) are defecated from the anus via the rectum . Contents ( hide ) 1 Components 1.1 Mouth 1.1. 1 Salivary
glands 1.1. 1.1 Saliva 1.1. 2 Tongue 1.1. 2.1 Taste 1.1. 3 Teeth 1.1. 4 Epiglottis 1.2 Pharynx 1.3 Esophagus 1.4 Diaphragm 1.5 Stomach 1.6 Spleen 1.7 Liver 1.7.
1 Bile 1.7. 2 Gallbladder 1.8 Pancreas 1.9 Lower gastrointestinal tract 1.9. 1 Small intestine 1.9. 2 Cecum 1.9.
</item 5>

<item 6>
Human digestive system
These are then absorbed by villi on the intestinal wall . If fats are not absorbed in this way in the small intestine problems can arise later in the large
intestine which is not equipped to absorb fats . Bile also helps in the absorption of vitamin K from the diet . Bile is collected and delivered through the
common hepatic duct . This duct joins with the cystic duct to connect in a common bile duct with the gallbladder . Bile is stored in the gallbladder for release
when food is discharged into the duodenum and also after a few hours . Gallbladder ( edit ) The gallbladder is a hollow part of the biliary tract that sits just
beneath the liver , with the gallbladder body resting in a small depression . It is a small organ where the bile produced by the liver is stored , before being
released into the small intestine . Bile flows from the liver through the bile ducts and into the gall bladder for storage . The bile is released in response to
cholecystokinin ( CCK ) a peptide hormone released from the duodenum .
</item 6>

<item 7>
Small intestine
The three major classes of nutrients that undergo digestion are proteins , lipids ( fats ) and carbohydrates : Proteins are degraded into small peptides and
amino acids before absorption . Chemical breakdown begins in the stomach and continues in the small intestine . Proteolytic enzymes , including trypsin and
chymotrypsin , are secreted by the pancreas and cleave proteins into smaller peptides . Carboxypeptidase , which is a pancreatic brush border enzyme , splits
one amino acid at a time . Aminopeptidase and dipeptidase free the end amino acid products . Lipids ( fats ) are degraded into fatty acids and glycerol .
Pancreatic lipase breaks down triglycerides into free fatty acids and monoglycerides . Pancreatic lipase works with the help of the salts from the bile secreted
by the liver and stored in the gall bladder . Bile salts attach to triglycerides to help emulsify them , which aids access by pancreatic lipase .
</item 7>

<item 8>
Small intestine
The individual epithelial cells also have finger - like projections known as microvilli . The functions of the plicae circulares , the villi , and the
microvilli are to increase the amount of surface area available for the absorption of nutrients , and to limit the loss of said nutrients to intestinal fauna .
Each villus has a network of capillaries and fine lymphatic vessels called lacteals close to its surface . The epithelial cells of the villi transport nutrients
from the lumen of the intestine into these capillaries ( amino acids and carbohydrates ) and lacteals ( lipids ) . The absorbed substances are transported via
the blood vessels to different organs of the body where they are used to build complex substances such as the proteins required by our body . The material that
remains undigested and unabsorbed passes into the large intestine . Absorption of the majority of nutrients takes place in the jejunum , with the following
notable exceptions : Iron is absorbed in the duodenum . Vitamin B12 and bile salts are absorbed in the terminal ileum . Water is absorbed by osmosis and lipids
by passive diffusion throughout the small intestine .
</item 8>

<item 9>
Human digestive system
In the duodenum , pancreatic lipase is secreted together with a co-enzyme , colipase to further digest the fat content of the chyme . From this breakdown ,
smaller particles of emulsified fats called chylomicrons are produced . There are also digestive cells called enterocytes lining the intestines ( the majority
being in the small intestine ) . They are unusual cells in that they have villi on their surface which in turn have innumerable microvilli on their surface .
All these villi make for a greater surface area , not only for the absorption of chyme but also for its further digestion by large numbers of digestive enzymes
present on the microvilli . The chylomicrons are small enough to pass through the enterocyte villi and into their lymph capillaries called lacteals . A milky
fluid called chyle , consisting mainly of the emulsified fats of the chylomicrons , results from the absorbed mix with the lymph in the lacteals . Chyle is then
transported through the lymphatic system to the rest of the body .
</item 9>

<item 10>
Human digestive system
The mucus component lubricates the walls of the intestine . When the digested food particles are reduced enough in size and composition , they can be absorbed
by the intestinal wall and carried to the bloodstream . The first receptacle for this chyme is the duodenal bulb . From here it passes into the first of the
three sections of the small intestine , the duodenum . ( The next section is the jejunum and the third is the ileum ) . The duodenum is the first and shortest
section of the small intestine . It is a hollow , jointed C - shaped tube connecting the stomach to the jejunum . It starts at the duodenal bulb and ends at the
suspensory muscle of duodenum . The attachment of the suspensory muscle to the diaphragm is thought to help the passage of food by making a wider angle at its
attachment . Most food digestion takes place in the small intestine . Segmentation contractions act to mix and move the chyme more slowly in the small intestine
allowing more time for absorption ( and these continue in the large intestine ) .
</item 10>
=== END ITEM id=d524fb2c7ba3dfc2 ===

=== ITEM id=107805e8c6658b9b ===
Gold sentences and facts:
Sentence 0: Bruce Willis as John McClane Jai Courtney as John `` Jack '' McClane , Jr . Sebastian Koch as Yuri Komarov Yuliya Snigir as Irina Komarova Sergei Kolesnikov as Viktor Chagarin Radivoje Bukvić as Alik Mary Elizabeth Winstead as Lucy McClane
  Fact 0.0: Bruce Willis plays John McClane.
  Fact 0.1: Jai Courtney plays John 'Jack' McClane, Jr.
  Fact 0.2: Sebastian Koch plays Yuri Komarov.
  Fact 0.3: Yuliya Snigir plays Irina Komarova.
  Fact 0.4: Sergei Kolesnikov plays Viktor Chagarin.
  Fact 0.5: Radivoje Bukvić plays Alik.
  Fact 0.6: Mary Elizabeth Winstead plays Lucy McClane.

Retrieved items:
<item 1>
A Good Day to Die Hard
Komarov eventually agrees on condition that he and his daughter are given safe passage out of Russia . Collins is eventually shot and killed while the McClanes
and Komarov come under heavy gunfire from Chagarin 's men , but they escape . They make their way to a hotel in the city to fetch the key to the vault
containing the file . There they meet up with Komarov 's daughter , Irina , as earlier planned . John grows suspicious of her shifty behavior , and is proven
correct when Alik and his men burst in and tie John and Jack up , while Komarov is taken as a hostage , and Irina confesses to informing on them for the ``
millions of dollars '' to be gained . Jack breaks free of his ties and kills the nearest guards using a Russian gun - knife , allowing the two to kill most of
the men . Alik and Irina , with Komarov still their hostage , return in a Mil Mi - 24 helicopter and try to kill them , but the two escape a second time . That
night , the two steal a car full of firearms and drive to Pripyat , Ukraine , where the vault with the file is located .
</item 1>

<item 2>
A Good Day to Die Hard
Casting ( edit ) Bruce Willis returned as John McClane , and has expressed a desire to shoot A Good Day to Die Hard and a sixth installment in the series before
retiring the character . When casting the role of Jack McClane , the studios considered several actors , including Liam Hemsworth and James Badge Dale , before
ultimately settling on Australian actor Jai Courtney . Mary Elizabeth Winstead also appeared in the film , reprising her role as McClane 's daughter Lucy .
However all her scenes were cut from the Extended release . Sebastian Koch played the film 's primary antagonist , Yuri Komarov , while Yuliya Snigir and Cole
Hauser featured as secondary characters Irina and Collins . The cast was completed by actors Amaury Nolasco as a friend of McClane , Pasha D. Lychnikoff as a
taxi driver , and Megalyn Echikunwoke , Anne Vyalitsyna , and Ivan Kamaras in smaller roles . Filming ( edit ) Production began in Hungary in April 2012 , with
the capital Budapest standing in for Moscow .
</item 2>

<item 3>
A Good Day to Die Hard
1 : 54 8 . `` Truckzilla ( Act 2 ) '' 2 : 00 9 . `` Father & Son '' 1 : 24 10 . `` To the Safe House '' 1 : 51 11 . `` Regroup '' 2 : 30 12 . `` Leaving the
Safe House '' 1 : 59 13 . `` Getting to the Dance Floor '' 1 : 34 14 . `` Too Many Kolbasas on the Dance Floor '' 3 : 53 15 . `` What 's So Funny ? '' 2 : 30 16
. `` McClanes Get the Bird '' 3 : 00 17 . `` Scumbags '' 2 : 05 18 . `` Entering Chernobyl '' 4 : 07 19 . `` Into the Vault '' 2 : 17 20 . `` Rubbed Out at the
Spa '' 2 : 07 21 . `` Sunshine Shootout '' 1 : 37 22 . `` Get to the Choppa ! '' 2 : 59 23 .
</item 3>

<item 4>
A Good Day to Die Hard
rogerebert.suntimes.com . Retrieved February 14 , 2013 . Jump up ^ Robbie Collin ( 14 February 2013 ) . `` Bruce Willis in A Good Day to Die Hard , review '' .
Telegraph.co.uk . London . Jump up ^ `` A Good Day to Die Hard review : New Bruce Willis film is an explosive escape from reality - Daily Mail Online '' . Mail
Online . London . February 15 , 2013 . Jump up ^ Daniel M. Kimmel ( February 14 , 2013 ) . `` Review -- A Good Day To Die Hard '' . New England Movies Weekly .
Retrieved February 14 , 2013 . Jump up ^ Rick Groen ( February 14 , 2013 ) . `` A Good Day to Die Hard : More messy than hard , but not dead yet '' . The Globe
and Mail . Toronto . Retrieved February 14 , 2013 . Jump up ^ `` A Good Day to Die Hard review : Feel the love '' . thestar.com . Toronto . 14 February 2013 .
</item 4>

<item 5>
A Good Day to Die Hard
18 January 2013 . Retrieved 17 February 2013 . Jump up ^ `` ' A Good Day to Die Hard ' German Premiere '' . Yahoo . movies.yahoo.com . February 5 , 2013 .
Retrieved February 15 , 2013 . Jump up ^ `` ' A Good Day to Die Hard ' London premiere '' . SeattlePI.com . Hearst Communications Inc . Retrieved February 15 ,
2013 . ^ Jump up to : Gregg Kilday ( February 14 , 2013 ) . `` Box Office Report : ' Die Hard ' Collects $840,000 at Midnight Screenings '' . The Hollywood
Reporter . Retrieved February 15 , 2013 . Jump up ^ `` Five - Film Die Hard Marathon Coming to Theaters February 13 '' . ComingSoon.net . CraveOnline . January
15 , 2013 . Retrieved February 15 , 2013 . Jump up ^ Ken Lombardi ( February 14 , 2013 ) . `` Bruce Willis has `` A Good Day to Die Hard '' `` . CBS News .
</item 5>

<item 6>
A Good Day to Die Hard
The main plot finds McClane travelling to Russia to get his estranged son , Jack , an undercover CIA agent , out of prison . He is soon caught in the crossfire
of a global terrorist plot . Alongside Willis , the film also stars Jai Courtney , Cole Hauser , Yuliya Snigir and Sebastian Koch as the film 's villain . Talks
of a fifth Die Hard film began before the release of the fourth installment , Live Free or Die Hard , with Willis affirming that the latter would not be the
last in the series , but pre-production did not start until September 2011 , when John Moore was officially announced as the director . Filming began in April
2012 , primarily in Budapest , Hungary . A Good Day to Die Hard premiered in Los Angeles on January 31 , 2013 , coinciding with the unveiling of a Die Hard
mural at the Fox Lot , and was released in certain East and Southeast Asian countries on February 7 and in the United States and Canada on February 13 . It is
the first Die Hard film to use Dolby Atmos Surround Mixing and the first to also be released in IMAX theaters .
</item 6>

<item 7>
A Good Day to Die Hard
`` Bruce Willis has `` A Good Day to Die Hard '' `` . CBS News . cbsnews.com . Retrieved February 15 , 2013 . Jump up ^ `` CinemaScore '' . cinemascore.com .
Jump up ^ A.O. Scott ( February 13 , 2013 ) . `` When Action Is the Family Business '' . The New York Times . Retrieved February 13 , 2013 . Jump up ^ Todd
McCarthy ( February 13 , 2013 ) . `` A Good Day to Die Hard : Film Review '' . The Hollywood Reporter . Retrieved February 13 , 2013 . Jump up ^ Kenneth Turan (
February 13 , 2013 ) . `` Movie Review : ' A Good Day to Die Hard ' an uninspired effort '' . Los Angeles Times . Retrieved February 13 , 2013 . Jump up ^
Richard Roeper ( February 14 , 2013 ) . `` A GOOD DAY TO DIE HARD ( R ) '' . rogerebert.suntimes.com . Retrieved February 14 , 2013 .
</item 7>

<item 8>
A Good Day to Die Hard
A Good Day to Die Hard - wikipedia A Good Day to Die Hard Jump to : navigation , search A Good Day to Die Hard Theatrical release poster Directed by John Moore
Produced by Alex Young Wyck Godfrey Written by Skip Woods Based on Characters by Roderick Thorp Starring Bruce Willis Jai Courtney Sebastian Koch Rasha Bukvić
Cole Hauser Yuliya Snigir Music by Marco Beltrami Cinematography Jonathan Sela Edited by Dan Zimmerman Production company Giant Pictures TSG Entertainment
Distributed by 20th Century Fox Release date January 31 , 2013 ( 2013 - 01 - 31 ) ( Leicester Square ) February 14 , 2013 ( 2013 - 02 - 14 ) ( United States )
Running time 97 minutes Country United States Language English Russian Budget $92 million Box office $304.7 million A Good Day to Die Hard is a 2013 American
action thriller film and the fifth installment in the Die Hard film series . The film was directed by John Moore and written by Skip Woods , and stars Bruce
Willis as John McClane .
</item 8>

<item 9>
A Good Day to Die Hard
( 2016 ) Retrieved from `` https://en.wikipedia.org/w/index.php?title=A_Good_Day_to_Die_Hard&oldid=836526640 '' Categories : 2013 films 2010s action thriller
films 2010s sequel films American action thriller films American films American sequel films Central Intelligence Agency in fiction Die Hard ( film series )
English - language films Films scored by Marco Beltrami Films about families Films about nuclear war and weapons Films about terrorism Films directed by John
Moore Films set in Moscow Films set in New York City Films set in Ukraine Films set in Washington , D.C.
</item 9>

<item 10>
A Good Day to Die Hard
March 21 , 2013 . External links ( edit ) Official website A Good Day to Die Hard on IMDb A Good Day to Die Hard at Box Office Mojo A Good Day to Die Hard at
Rotten Tomatoes A Good Day to Die Hard at Metacritic Die Hard Films Die Hard Die Hard 2 Die Hard with a Vengeance Live Free or Die Hard A Good Day to Die Hard
Characters John McClane Video games Die Hard Die Hard Arcade Die Hard Trilogy Die Hard Trilogy 2 : Viva Las Vegas Die Hard : Nakatomi Plaza Die Hard : Vendetta
Other Die Hard : Year One The Detective novel film Nothing Lasts Forever 58 Minutes Dynamite Cop Val Verde Roderick Thorp Films directed by John Moore Behind
Enemy Lines ( 2001 ) Flight of the Phoenix ( 2004 ) The Omen ( 2006 ) Max Payne ( 2008 ) A Good Day to Die Hard ( 2013 ) I.T.
</item 10>

<item 11>
A Good Day to Die Hard
A Good Day to Die Hard was a box office success but received overwhelmingly negative reviews for its implausible action sequences , cinematography , weak plot ,
cliched script , and lack of characterization , although the special effects were praised . It is the first film produced by TSG Entertainment , since
distributor 20th Century Fox 's departure from Dune Entertainment upon the completion of their distribution contract at the end of 2012 . Contents ( hide ) 1
Plot 2 Cast 3 Production 3.1 Pre-production 3.2 Casting 3.3 Filming 3.4 Post-production 4 Soundtrack 5 Release 6 Reception 6.1 Box office 6.2 Home media 7
References 8 External links Plot ( edit ) In Moscow , Viktor Chagarin , a high - ranking , but corrupt , Russian official plans to incriminate former
billionaire and government whistleblower Yuri Komarov in an imminent rigged trial unless Komarov hands over a secret file believed to contain evidence
incriminating Chagarin . Separately , Jack McClane , who has been arrested after an assassination attempt , negotiates for a shorter sentence by offering to
testify against Komarov .
</item 11>

<item 12>
A Good Day to Die Hard
Box Office Mojo . February 14 , 2013 . Retrieved February 24 , 2013 . ^ Jump up to : Philip ( 2013 - 02 - 05 ) . `` A Good Mural to DIE HARD '' . Crave Online .
Retrieved 2013 - 02 - 08 . Jump up ^ `` ' A Good Day To Die Hard International Release Dates ' '' . Retrieved 2012 - 10 - 20 . ^ Jump up to : `` A Good Day to
Die Hard Reviews '' . Rotten Tomatoes . Flixster . Retrieved July 8 , 2013 . ^ Jump up to : `` A Good Day to Die Hard ( 2013 ) : Reviews '' . Metacritic . CNET
Networks . Retrieved June 12 , 2013 . Jump up ^ `` John Moore to Direct Dire Hard 5 '' . IFTN . Retrieved 2 September 2011 . Jump up ^ `` Die Hard 24 / 7
Originally Involved John McClane & Jack Bauer ? '' . firstshowing.net.
</item 12>

<item 13>
A Good Day to Die Hard
Kenneth Turan of the Los Angeles Times gave the film a 2 / 5 and remarked that it lacked `` inspiration '' , and that the onscreen rivalry of Willis and
Courtney was `` more irritant than enticement . '' Richard Roeper , standing in for Roger Ebert on Ebert 's website , rated the film one and a half stars out of
four , criticizing the implausibility of the action sequences , as well as the film 's lack of sufficient characterization for McClane and the villains as
compared to the other films in the series . He says that `` McClane has been stripped of any real traces of an actual three - dimensional character , '' and
that the film `` never giv ( es ) us a chance to get the least bit involved with any of these characters . '' Among the rare positive reviews , Robbie Collin
for The Telegraph remarked that `` Yet even though the ride finally stalls , A Good Day To Die Hard has been thrustingly outrageous enough in its earlier
moments to coast to the finish line on momentum . '' .
</item 13>

<item 14>
A Good Day to Die Hard
Roman Luknár makes an apperance as Anton , a business associate of Chagarin . Ganxsta Zolee makes a brief cameo as a MRAP driver . Production ( edit )
Pre-production ( edit ) Production was formally announced in 2010 , with X-Men Origins : Wolverine and The A-Team writer Skip Woods confirmed as the film 's
screenwriter . Noam Murro was originally attached to direct the film but left production to direct the 300 prequel , 300 : Rise of an Empire . John Moore was
subsequently drafted in to replace him . The film was originally titled `` Die Hard 24 / 7 '' . The media speculated that the film would be a crossover between
the Die Hard and 24 series , with Kiefer Sutherland to reprise his role as Jack Bauer alongside John McClane . This was never confirmed by the studio , and the
film 's title was later revealed to be A Good Day to Die Hard -- with no further mention of any involvement from the 24 series -- with a release date of
February 14 , 2013 .
</item 14>

<item 15>
A Good Day to Die Hard
Retrieved 2012 - 02 - 22 . Jump up ^ `` Mary Elizabeth Winstead to Return as John McClane 's Daughter in A Good Day To Die Hard '' . Collider.com. 2012 - 08 -
07 . Retrieved 2012 - 08 - 07 . Jump up ^ http://www.movie-censorship.com/report.php?ID=175700 ^ Jump up to : `` A Good Day to Die Hard ' Finds a Couple of Male
and Female Villains '' . firstshowing.net. 2012 - 04 - 04 . Retrieved 2012 - 04 - 04 . Jump up ^ `` Cole Hauser Joins Bruce Willis In A Good Day To Die Hard ''
. deadline.com. 2012 - 05 - 08 . Retrieved 2012 - 05 - 08 . ^ Jump up to : Sneider , Jeff ( 2012 - 05 - 14 ) . `` Latest in ' Die Hard ' series adds two '' .
Variety . Retrieved 2012 - 05 - 31 .
</item 15>

<item 16>
A Good Day to Die Hard
Meanwhile , Jack 's father , NYPD Detective John McClane , who has not been in touch with his son for several years , has learned his son is in trouble and ,
taken to the airport by his daughter Lucy McClane , flies to Russia to help . As John arrives and approaches the courthouse where Komarov is on trial , a bomb
explosion , orchestrated by Chagarin 's henchman Alik , occurs in the courthouse and Jack breaks free with Komarov . Seeing his son , John confronts him , but
their dispute is cut short as Alik and his men chase them in a US Cougar MRAP through the streets of Moscow . John , Jack , and Komarov manage to escape .
Hiding in a safe house , John finds out that his son is a CIA officer and has been on an undercover operation for the past three years . Jack 's partner ,
Collins , demands the file 's location from Komarov so that the CIA can bring Chagarin down . Komarov eventually agrees on condition that he and his daughter
are given safe passage out of Russia .
</item 16>

<item 17>
A Good Day to Die Hard
Komarov remarks that Jack will get to watch his father die , prompting Jack to hurl him off the rooftop into the path of the spinning helicopter rotors ,
killing him . As Jack and John reunite inside the building , Irina tries to avenge her father by ramming the helicopter , now out of ammunition , into the
building in a suicide attack . Father and son survive by leaping off the building into a large pool of water , as the helicopter crashes and explodes , killing
Irina . In the end , the McClanes return home and reunite with Lucy on the tarmac . Cast ( edit ) Bruce Willis as John McClane Jai Courtney as John `` Jack ''
McClane , Jr . Sebastian Koch as Yuri Komarov Yuliya Snigir as Irina Komarova Sergei Kolesnikov as Viktor Chagarin Radivoje Bukvić as Alik Mary Elizabeth
Winstead as Lucy McClane Additional cast members include CIA operatives : Aldis Hodge as Lt. Foxy and Cole Hauser as Mike Collins . Amaury Nolasco appears as
Murphy , an NYPD detective and McClane 's friend .
</item 17>

<item 18>
A Good Day to Die Hard
`` Get to the Choppa ! '' 2 : 59 23 . `` Chopper Takedown '' 3 : 26 24 . `` It 's Hard to Kill a McClane '' 2 : 59 25 . `` Triple Vodka Rhapsody '' 1 : 55 26 .
`` McClane 's Brain '' 2 : 00 Release ( edit ) # 46 TruSpeed Porsche GT3 during a race of the 2012 Supercup ( that ran as a support to the 2012 USGP ) promoting
the release date on February 14 , 2013 . On January 31 , 2013 , 20th Century Fox held a special tribute to the 25th anniversary of the Die Hard series by
unveiling a mural of a scene from Die Hard ( 1988 ) on Sound Stage 8 of the Fox Lot . Afterward , the premiere screening of A Good Day to Die Hard was shown .
Two additional premieres were held in Europe leading up to the film 's commercial release : one in Berlin , Germany on February 4 and the second in London ,
England on February 7 .
</item 18>

<item 19>
A Good Day to Die Hard
Rick Groen of The Globe and Mail criticized the action scenes as being `` messy '' , but concluded his review saying that the film `` continues the franchise
without undue embarrassment . '' Peter Howell of The Toronto Star remarked that Willis and Courtney made a strong estranged family duo and that the film had a
nice drinking game routine going for it with how many times McClane exclaims `` I 'm on vacation ! '' during the running time . Box Office ( edit ) A Good Day
to Die Hard grossed $67,349,198 in North America and $237,304,984 in other territories for a worldwide total of $304,654,182 , collecting more than three times
its $92 million budget . In North America , A Good Day to Die Hard grossed an estimated $840,000 from its night showings at 2,328 locations on Wednesday ,
February 13 , 2013 . The next day , at an additional 1,225 locations , the film managed to accumulate $8,239,116 , opening at # 2 behind Safe Haven .
</item 19>

<item 20>
A Good Day to Die Hard
A Good Day to Die Hard was commercially released first in Indonesia on February 6 , 2013 , and then opened in certain East and Southeast Asian territories on
February 7 . In the United States and Canada , the film was distributed to 2,328 theaters for night showings on February 13 . Select theaters also held a one -
time special marathon of all Die Hard films to lead up to A Good Day to Die Hard 's nationwide release , with Bruce Willis making a personal appearance at one
of these marathons in New York City to thank fans . The film then expanded to a total of 3,553 theaters , including IMAX theaters , on February 14 . Reception (
edit ) On Rotten Tomatoes , the film has an approval rating of 14 % based on 219 reviews , with an average rating of 3.9 / 10 . The site 's critical consensus
reads , `` A Good Day to Die Hard is the weakest entry in a storied franchise , and not even Bruce Willis ' smirking demeanor can enliven a cliched , uninspired
script . ''
</item 20>
=== END ITEM id=107805e8c6658b9b ===
