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

=== ITEM id=7285b62c29e45a8e ===
Gold sentences and facts:
Sentence 0: Angular cheilitis can be caused by infection , irritation , or allergies . Infections include by fungi such as Candida albicans and bacteria such as Staph . aureus . Irritants include poorly fitting dentures , licking the lips or drooling , mouth breathing resulting in a dry mouth , sun exposure , overclosure of the mouth , smoking , and minor trauma . Allergies may include substances like toothpaste , makeup , and food . Often a number of factors are involved . Other factors may include poor nutrition or poor immune function . Diagnosis may be helped by testing for infections and patch testing for allergies .
  Fact 0.0: Angular cheilitis can be caused by infection.
  Fact 0.1: Angular cheilitis can be caused by irritation.
  Fact 0.2: Angular cheilitis can be caused by allergies.
  Fact 0.3: Infections that cause angular cheilitis include infection by fungi such as Candida albicans.
  Fact 0.4: Infections that cause angular cheilitis include infection by bacteria such as Staph. aureus.
  Fact 0.5: Irritants that cause angular cheilitis include poorly fitting dentures.
  Fact 0.6: Irritants that cause angular cheilitis include licking the lips or drooling.
  Fact 0.7: Irritants that cause angular cheilitis include mouth breathing resulting in a dry mouth.
  Fact 0.8: Irritants that cause angular cheilitis include sun exposure.
  Fact 0.9: Irritants that cause angular cheilitis include overclosure of the mouth.
  Fact 0.10: Irritants that cause angular cheilitis include smoking.
  Fact 0.11: Irritants that cause angular cheilitis include minor trauma.
  Fact 0.12: Allergies that cause angular cheilitis may include substances like toothpaste.
  Fact 0.13: Allergies that cause angular cheilitis may include substances like makeup.
  Fact 0.14: Allergies that cause angular cheilitis may include substances like food.
  Fact 0.15: Often a number of factors are involved in angular cheilitis.
  Fact 0.16: Other factors may include poor nutrition.
  Fact 0.17: Other factors may include poor immune function.
  Fact 0.18: Diagnosis of angular cheilitis may be helped by testing for infections.
  Fact 0.19: Diagnosis of angular cheilitis may be helped by patch testing for allergies.

Retrieved items:
<item 1>
Angular cheilitis
The term `` cheilocandidiasis '' describes exfoliative ( flaking ) lesions of the lips and the skin around the lips , and is caused by a superficial candidal
infection due to chronic lip licking . Less severe cases occur during cold , dry weather , and is a form of chapped lips . Individuals may lick their lips in an
attempt to provide a temporary moment of relief , only serving to worsen the condition . The sunscreen in some types of lip balm degrades over time into an
irritant . Using expired lipbalm can initiate mild angular cheilitis , and when the person applies more lipbalm to alleviate the cracking , it only aggravates
it . Because of the delayed onset of contact dermatitis and the recovery period lasting days to weeks , people typically do not make the connection between the
causative agent and the symptoms . Nutritional deficiencies ( edit ) Several different nutritional deficiency states of vitamins or minerals have been linked to
AC . It is thought that in about 25 % of people with AC , iron deficiency or deficiency of B vitamins are involved . Nutritional deficiencies may be a more
common cause of AC in Third World countries .
</item 1>

<item 2>
Angular cheilitis
A cold sore at the corner of the mouth behaves similarly to elsewhere on the lips , and follows a pattern of vesicle ( blister ) formation followed by rupture
leaving a crusted sore which resolves in about 7 -- 10 days , and recurs in the same spot periodically , especially during periods of stress . Rather than
utilizing antifungal creams , angular herpes simplex is treated in the same way as a cold sore , with topical antiviral drugs such as aciclovir . Irritation
contact dermatitis ( edit ) A famous sketch by Leonardo da Vinci in preparation to depict the face of Judas Iscariot in The Last supper . The subject shows
overclosure of the jaws and loss of facial support around the mouth . Pronounced skin folds extending from the corner of the mouth . Main article : Irritant
contact dermatitis 22 % of cases of angular cheilitis are due to irritants . Saliva contains digestive enzymes , which may have a degree of digestive action on
tissues if they are left in contact . The corner of the mouth is normally exposed to saliva more than any other part of the lips .
</item 2>

<item 3>
Angular cheilitis
External links ( edit ) Classification V T D ICD - 10 : K13. 0 ICD - 9 - CM : 528.5 , 686.8 MeSH : D002613 Wikimedia Commons has media related to Angular
cheilitis . Oral and maxillofacial pathology ( K00 -- K06 , K11 -- K14 , 520 -- 525 , 527 -- 529 ) Lips Cheilitis Actinic Angular Plasma cell Cleft lip
Congenital lip pit Eclabium Herpes labialis Macrocheilia Microcheilia Nasolabial cyst Sun poisoning Trumpeter 's wart Tongue Ankyloglossia Black hairy tongue
Caviar tongue Crenated tongue Cunnilingus tongue Fissured tongue Foliate papillitis Glossitis Geographic tongue Median rhomboid glossitis Transient lingual
papillitis Glossoptosis Hypoglossia Lingual thyroid Macroglossia Microglossia Rhabdomyoma Palate Bednar 's aphthae Cleft palate High - arched palate Palatal
cysts of the newborn Inflammatory papillary hyperplasia Stomatitis nicotina Torus palatinus Oral mucosa
</item 3>

<item 4>
Angular cheilitis
Inflammatory bowel diseases ( such as Crohn 's disease or ulcerative colitis ) can be associated with angular cheilitis . In Crohn 's , it is likely the result
of malabsorption and immunosuppressive therapy which gives rise to the sores at the corner of the mouth . Glucagonomas are rare pancreatic endocrine tumors
which secrete glucagon , and cause a syndrome of dermatitis , glucose intolerance , weight loss and anemia . AC is a common feature of glucagonoma syndrome .
Infrequently , angular cheilitis may be one of the manifestations of chronic mucocutaneous candidiasis , and sometimes cases of oropharyngeal or esophageal
candidiasis may accompany angular cheilitis . Angular cheilitis may be present in human immunodeficiency virus infection , neutropenia , or diabetes . Angular
cheilitis is more common in people with eczema because their skin is more sensitive to irritants .
</item 4>

<item 5>
Angular cheilitis
Nutritional deficiencies may be a more common cause of AC in Third World countries . Chronic iron deficiency may also cause koilonychia ( spoon shaped deformity
of the fingernails ) and glossitis ( inflammation of the tongue ) . It is not completely understood how iron deficiency causes AC , but it is known that it
causes a degree of immunocompromise ( decreased efficiency of the immune system ) which may in turn allow an opportunistic infection of candida . Vitamin B2
deficiency ( ariboflavinosis ) may also cause AC , and other conditions such as redness of mucous membranes , magenta colored glossitis ( pink inflammation of
the tongue ) . Vitamin B5 deficiency may also cause AC , along with glossitis , and skin changes similar to seborrhoeic dermatitis around the eyes , nose and
mouth . Vitamin B12 deficiency is sometimes responsible for AC , and commonly occurs together with folate deficiency ( a lack of folic acid ) , which also
causes glossitis and megaloblastic anemia .
</item 5>

<item 6>
Angular cheilitis
In some cases , the lesion may be confined to the mucosa of the lips , and in other cases the lesion may extend past the vermilion border ( the edge where the
lining on the lips becomes the skin on the face ) onto the facial skin . Initially , the corners of the mouth develop a gray - white thickening and adjacent
erythema ( redness ) . Later , the usual appearance is a roughly triangular area of erythema , edema ( swelling ) and breakdown of skin at either corner of the
mouth . The mucosa of the lip may become fissured ( cracked ) , crusted , ulcerated or atrophied . There is not usually any bleeding . Where the skin is
involved , there may be radiating rhagades ( linear fissures ) from the corner of the mouth . Infrequently , the dermatitis ( which may resemble eczema ) can
extend from the corner of the mouth to the skin of the cheek or chin . If Staphylococcus aureus is involved , the lesion may show golden yellow crusts .
</item 6>

<item 7>
Angular cheilitis
Vitamin B3 deficiency ( pellagra ) is another possible cause , and in which other association conditions such as dermatitis , diarrhea , dementia and glossitis
can occur . Biotin ( vitamin B7 ) deficiency has also been reported to cause AC , along with hair loss ( alopecia ) and dry eyes . Zinc deficiency is known to
cause AC . Other symptoms may include diarrhea , alopecia and dermatitis . Acrodermatitis enteropathica is an autosomal recessive genetic disorder causing
impaired absorption of zinc , and is associated with AC . In general , these nutritional disorders may be caused by malnutrition , such as may occur in
alcoholism or in poorly considered diets , or by malabsorption secondary to gastrointestinal disorders ( e.g. Coeliac disease or chronic pancreatitis ) or
gastrointestinal surgeries ( e.g. pernicious anemia caused by ileal resection in Crohn 's disease ) . Systemic disorders ( edit ) Some systemic disorders are
involved in angular cheilitis by virtue of their association with malabsorption and the creation of nutritional deficiencies described above . Such examples
include people with anorexia nervosa .
</item 7>

<item 8>
Angular cheilitis
Such examples include people with anorexia nervosa . Other disorders may cause lip enlargement ( e.g. orofacial granulomatosis ) , which alters the local
anatomy and extenuates the skin folds at the corners of the mouth . More still may be involved because they affect the immune system , allowing normally
harmless organisms like Candida to become pathogenic and cause an infection . Xerostomia ( dry mouth ) is thought to account for about 5 % of cases of AC .
Xerostomia itself has many possible causes , but commonly the cause may be side effects of medications , or conditions such as Sjögren 's syndrome . Conversely
, conditions which cause drooling or sialorrhoea ( excessive salivation ) can cause angular cheilitis by creating a constant wet environment in the corners of
the mouth . About 25 % of people with Down syndrome appear to have AC . This is due to relative macroglossia , an apparently large tongue in a small mouth ,
which may constantly stick out of the mouth causing maceration of the corners of the mouth with saliva .
</item 8>

<item 9>
Angular cheilitis
Examples include cocaine , methamphetamines , heroin , and hallucinogens . Allergic contact dermatitis ( edit ) See also : Allergic contact cheilitis , Allergic
contact dermatitis , and Allergic contact stomatitis Patch test Allergic reactions may account for about 25 -- 34 % of cases of generalized cheilitis ( i.e. ,
inflammation not confined to the angles of the mouth ) . It is unknown how frequently allergic reactions are responsible for cases of angular cheilitis , but
any substance capable of causing generalized allergic cheilitis may present involving the corners of the mouth alone . Examples of potential allergens include
substances that may be present in some types of lipstick , toothpaste , acne products , cosmetics , chewing gum , mouthwash , foods , dental appliances , and
materials from dentures or mercury containing amalgam fillings . It is usually impossible to tell the difference between irritant contact dermatitis and
allergic contact dermatitis without a patch test . Diagnosis ( edit ) Photographic Comparison of : 1 ) a Canker Sore - inside the mouth , 2 ) Herpes , 3 )
Angular Cheilitis and 4 ) Chapped Lips .
</item 9>

<item 10>
Angular cheilitis
It is thought that reduced vertical dimension of the lower face may be a contributing factor in up to 11 % of elderly persons with angular cheilitis and in up
to 18 % of denture wearers who have angular cheilitis . Reduced vertical dimension can also be caused by tooth migration , wearing orthodontic appliances , and
elastic tissue damage caused by ultraviolet light exposure and smoking . Habits or conditions that keep the corners of the mouth moist might include chronic lip
licking , thumb sucking ( or sucking on other objects such as pens , pipes , lollipops ) , dental cleaning ( e.g. flossing ) , chewing gum , hypersalivation ,
drooling and mouth breathing . Some consider habitual lip licking or picking to be a form of nervous tic , and do not consider this to be true angular cheilitis
, instead calling it perlèche ( derived from the French word pourlècher meaning `` to lick one 's lips '' ) , or `` factitious cheilitis '' is applied to this
habit .
</item 10>

<item 11>
Angular cheilitis
The corner of the mouth is normally exposed to saliva more than any other part of the lips . Reduced lower facial height ( vertical dimension or facial support
) is usually caused by edentulism ( tooth loss ) , or wearing worn down , old dentures or ones which are not designed optimally . This results in overclosure of
the mandible ( collapse of the jaws ) , which extenuates the angular skin folds at the corners of the mouth , in effect creating an intertriginous skin crease .
The tendency of saliva to pool in these areas is increased , constantly wetting the area , which may cause tissue maceration and favors the development of a
yeast infection . As such , angular cheilitis is more commonly seen in edentulous people ( people without any teeth ) . It is by contrast uncommon in persons
who retain their natural teeth . Angular cheilitis is also commonly seen in denture wearers . Angular cheilitis is present in about 30 % of people with denture
- related stomatitis .
</item 11>

<item 12>
Angular cheilitis
Some studies have linked the initial onset of angular cheilitis with nutritional deficiencies , especially of the B ( B2 - riboflavin ) vitamins and iron (
which causes iron deficiency anemia ) , which in turn may be evidence of malnutrition or malabsorption . Angular cheilitis can be a manifestation of contact
dermatitis , which is considered in two groups ; irritational and allergic . Infection ( edit ) The involved organisms are : Candida species alone ( usually
Candida albicans ) , which accounts for about 20 % of cases , Bacterial species , either : Staphylococcus aureus alone , which accounts for about 20 % of cases
, β - hemolytic streptococci alone . These types of bacteria have been detected in between 8 -- 15 % of cases of angular cheilitis , but less commonly are they
present in isolation , Or a combination of the above organisms , ( a polymicrobial infection ) with about 60 % of cases involving both C. albicans and S. aureus
. Candida can be detected in 93 % of angular cheilitis lesions .
</item 12>

<item 13>
Angular cheilitis
Identification of the underlying cause is essential for treating chronic cases . The lesions may resolve when the underlying disease is treated , e.g. with a
course of oral iron or B vitamin supplements . Patch testing is recommended by some in cases which are resistant to treatment and where allergic contact
dermatitis is suspected . Prognosis ( edit ) Most cases of angular cheilitis respond quickly when antifungal treatment is used . In more long standing cases ,
the severity of the condition often follows a relapsing and remitting course over time . The condition can be difficult to treat and can be prolonged .
Epidemiology ( edit ) AC is a relatively common condition , accounting for between 0.7 -- 3.8 % of oral mucosal lesions in adults and between 0.2 -- 15.1 % in
children , though overall it occurs most commonly in adults in the third to sixth decades of life . It occurs worldwide , and both males and females are
affected . Angular cheilitis is the most common presentation of fungal and bacterial infections of the lips . References ( edit ) Jump up ^ Pindborg , Jens
Jørgen ( 1973 ) .
</item 13>

<item 14>
Angular cheilitis
Atlas of Diseases of the Oral Mucosa . Saunders . ISBN 9780721672649 . Archived from the original on 10 September 2017 . Retrieved 17 September 2014 . Angular
cheilosis : The lateral lip fissures , well known among denture wearers , have been called by a variety of names , such as `` rhagades '' , `` perleche '' , ``
angular cheilitis '' , and `` angular cheilosis '' . ^ Jump up to : Park , KK ; Brodell , RT ; Helms , SE ( June 2011 ) . `` Angular cheilitis , part 1 : local
etiologies '' . Cutis. 87 ( 6 ) : 289 -- 95 . PMID 21838086 . ^ Jump up to : Lyons , Faye ( 2014 ) . Dermatology for the Advanced Practice Nurse . Springer
Publishing Company . p. 95 . ISBN 9780826136442 . Archived from the original on 2016 - 08 - 16 .
</item 14>

<item 15>
Angular cheilitis
Angular cheilitis - wikipedia Angular cheilitis Jump to : navigation , search Angular cheilitis Synonyms Rhagades , perlèche , cheilosis , angular cheilosis ,
commissural cheilitis , angular stomatitis Bilateral angular cheilitis in an elderly individual with false teeth , iron deficiency anemia and dry mouth
Pronunciation / kaɪˈlaɪtɪs / Specialty Dermatology Symptoms Redness , skin breakdown and crusting at the corner of the mouth Usual onset Children , 30s to 60s
Duration Days to years Causes Infection , irritation , allergies Treatment Based on cause , barrier cream Frequency 0.7 % of the population Angular cheilitis (
AC ) , is inflammation of one or both corners of the mouth . Often the corners are red with skin breakdown and crusting . It can also be itchy or painful . The
condition can last for days to years . Angular cheilitis is a type of cheilitis ( inflammation of the lips ) . Angular cheilitis can be caused by infection ,
irritation , or allergies . Infections include by fungi such as Candida albicans and bacteria such as Staph .
</item 15>

<item 16>
Angular cheilitis
This involves having dentures properly fitted and disinfected . Commercial preparations are marketed for this purpose , although dentures may be left in dilute
( 1 : 10 concentration ) household bleach overnight , but only if they are entirely plastic and do not contain any metal parts , and with rinsing under clean
water before use . Improved denture hygiene is often required thereafter , including not wearing the denture during sleep and cleaning it daily . For more
information , see Denture - related stomatitis . Secondly , there may be a need to increase the vertical dimension of the lower face to prevent overclosure of
the mouth and formation of deep skin folds . This may require the construction of a new denture with an adjusted bite . Rarely , in cases resistant to normal
treatments , surgical procedures such as collagen injections ( or other facial fillers such as autologous fat or crosslinked hyaluronic acid ) are used in an
attempt to restore the normal facial contour . Other measures which seek to reverse the local factors that may be contributing to the condition include
improving oral hygiene , stopping smoking or other tobacco habits and use of a barrier cream ( e.g. zinc oxide paste ) at night .
</item 16>

<item 17>
Angular cheilitis
Other conditions possibly associated include plasma cell gingivitis , Melkersson - Rosenthal syndrome , or sideropenic dysphagia ( also called Plummer - Vinson
syndrome or Paterson - Brown - Kelly syndrome ) . Drugs ( edit ) Several drugs may cause AC as a side effect , by various mechanisms , such as creating drug -
induced xerostomia . Various examples include isotretinoin , indinavir , and sorafenib . Isotretinoin ( Accutane ) , an analog of vitamin A , is a medication
which dries the skin . Less commonly , angular cheilitis is associated with primary hypervitaminosis A , which can occur when large amounts of liver ( including
cod liver oil and other fish oils ) are regularly consumed or as a result from an excess intake of vitamin A in the form of vitamin supplements . Recreational
drug users may develop AC . Examples include cocaine , methamphetamines , heroin , and hallucinogens .
</item 17>

<item 18>
Angular cheilitis
zinc oxide paste ) at night . Thirdly , treatment of the infection and inflammation of the lesions themselves is addressed . This is usually with topical
antifungal medication , such as clotrimazole , amphotericin B , ketoconazole , or nystatin cream . Some antifungal creams are combined with corticosteroids such
as hydrocortisone or triamcinolone to reduce inflammation , and certain antifungals such as miconazole also have some antibacterial action .
Diiodohydroxyquinoline is another topical therapy for angular cheilitis . If Staphylococcus aureus infection is demonstrated by microbiological culture to be
responsible ( or suspected ) , the treatment may be changed to fusidic acid cream , an antibiotic which is effective against this type of bacteria . Aside from
fusidic acid , neomycin , mupirocin , metronidazole , and chlorhexidine are alternative options in this scenario . Finally , if the condition appears resistant
to treatment , investigations for underlying causes such as anemia or nutrient deficiencies or HIV infection . Identification of the underlying cause is
essential for treating chronic cases .
</item 18>

<item 19>
Angular cheilitis
In the developing world , iron and vitamin deficiencies are a common cause . Contents ( hide ) 1 Signs and symptoms 2 Causes 2.1 Infection 2.2 Irritation
contact dermatitis 2.3 Nutritional deficiencies 2.4 Systemic disorders 2.5 Drugs 2.6 Allergic contact dermatitis 3 Diagnosis 3.1 Classification 4 Management 5
Prognosis 6 Epidemiology 7 References 8 External links Signs and symptoms ( edit ) Angular cheilitis -- a fissure running in the corner of the mouth with
reddened , irritated facial skin adjacent . A fairly mild case of angular cheilitis extending onto the facial skin in a young person ( affected area is within
the black oval ) . Angular cheilitis is a fairly non specific term which describes the presence of an inflammatory lesion in a particular anatomic site ( i.e.
the corner of the mouth ) . As there are different possible causes and contributing factors from one person to the next , the appearance of the lesion is
somewhat variable . The lesions are more commonly symmetrically present on both sides of the mouth , but sometimes only one side may be affected .
</item 19>

<item 20>
Angular cheilitis
In chronic angular cheilitis , there may be suppuration ( pus formation ) , exfoliation ( scaling ) and formation of granulation tissue . Sometimes contributing
factors can be readily seen , such as loss of lower face height from poorly made or worn dentures , which results in mandibular overclosure ( `` collapse of
jaws '' ) . If there is a nutritional deficiency underlying the condition , various other signs and symptoms such as glossitis ( swollen tongue ) may be present
. In people with angular cheilitis who wear dentures , often there may be erythematous mucosa underneath the denture ( normally the upper denture ) , an
appearance consistent with denture - related stomatitis . Typically the lesions give symptoms of soreness , pain , pruritus ( itching ) or burning or a raw
feeling . Causes ( edit ) Angular cheilitis is thought to be multifactorial disorder of infectious origin , with many local and systemic predisposing factors .
The sores in angular cheilitis are often infected with fungi ( yeasts ) , bacteria , or a combination thereof ; this may represent a secondary , opportunistic
infection by these pathogens .
</item 20>
=== END ITEM id=7285b62c29e45a8e ===

=== ITEM id=a7512f9d50fb1db7 ===
Gold sentences and facts:
Sentence 0: The Homestead Acts were several United States federal laws that gave an applicant ownership of land , typically called a `` homestead , '' at no cost . In all , more than 270 million acres of public land , or nearly 10 % of the total area of the U.S. , was given away free to 1.6 million homesteaders ; most of the homesteads were west of the Mississippi River .
  Fact 0.0: The Homestead Acts were several United States federal laws.
  Fact 0.1: The Homestead Acts gave an applicant ownership of land.
  Fact 0.2: The land given under the Homestead Acts is typically called a homestead.
  Fact 0.3: The land was given at no cost.
  Fact 0.4: More than 270 million acres of public land were given away free under the Homestead Acts.
  Fact 0.5: The 270 million acres of public land were nearly 10% of the total area of the U.S.
  Fact 0.6: The public land was given away free to 1.6 million homesteaders.
  Fact 0.7: Most of the homesteads were west of the Mississippi River.
Sentence 1: An extension of the Homestead Principle in law , the Homestead Acts were an expression of the `` Free Soil '' policy of Northerners who wanted individual farmers to own and operate their own farms , as opposed to Southern slave - owners who wanted to buy up large tracts of land and use slave labor , thereby shutting out free white men .
  Fact 1.0: The Homestead Acts were an extension of the Homestead Principle in law.
  Fact 1.1: The Homestead Acts were an expression of the 'Free Soil' policy of Northerners.
  Fact 1.2: Northerners with the Free Soil policy wanted individual farmers to own and operate their own farms.
  Fact 1.3: Southern slave-owners, as opposed to Northerners, wanted to buy up large tracts of land.
  Fact 1.4: Southern slave-owners wanted to use slave labor on large tracts of land.
  Fact 1.5: Southern slave-owners' land purchases would shut out free white men.

Retrieved items:
<item 1>
Homestead Acts
Some scholars believe the acreage limits were reasonable when the act was written , but reveal that no one understood the physical conditions of the plains .
According to Hugh Nibley , much of the rain forest west of Portland , Oregon was acquired by the Oregon Lumber Company by illegal claims under the Act .
Nonetheless , in 1995 , a random survey of 178 members of the Economic History Association found that 70 percent of economists and 84 percent of economic
historians disagreed that `` Nineteenth - century U.S. land policy , which attempted to give away free land , probably represented a net drain on the productive
capacity of the country . '' Related Acts in other countries ( edit ) Canada ( edit ) Similar laws were passed in Canada : The Legislative Assembly of Ontario
passed The Free Grants and Homestead Act in 1868 , which introduced a conditional scheme to an existing free grant plan previously authorized by the Province of
Canada in The Public Lands Act of 1860 .
</item 1>

<item 2>
Homestead Acts
The filing fee was eighteen dollars ( or ten to temporarily hold a claim to the land ) . Immigrants , farmers without their own land , single women , and former
slaves could all qualify . The fundamental racial qualification was that one had to be a citizen , or have filed a declaration of intention to become a citizen
, and so the qualification changed over the years with the varying legal qualifications for citizenship . African - Americans became qualified with the passage
of the Fourteenth Amendment in 1868 . South Asians and East Asians who had been born in the United States became qualified with the decision of United States v.
Wong Kim Ark in 1898 , but little high - quality land remained available by that time . For immigrants the fundamental qualification was that they had to be
permitted to enter the country ( which was usually co-extensive with being allowed to file a declaration of intention to become a citizen ) . During the 1800s ,
the bulk of immigrants were from Europe , with immigrants from South Asia and East Asia being largely excluded , and ( voluntary ) immigrants from Africa were
permitted but uncommon .
</item 2>

<item 3>
Homestead Acts
They had to live there for five years , build a house and cultivate a third of the land , if already open , or a fifth if bush had to be cleared . The land was
forfeited if they did n't clear enough bush . This contributed to rapid deforestation . Elsewhere in the British Empire ( edit ) Similar in intent , the British
Crown Lands Acts were extended to several of the Empire 's territories , and many are still in effect , to some extent , today . For instance , the Australian
selection acts were passed in the various Australian colonies following the first , in 1861 , in New South Wales . In popular Culture ( edit ) Laura Ingalls
Wilder 's Little House on the Prairie series describes her father and family claiming a homestead in Kansas , and later Dakota Territory . Willa Cather 's
novels , O Pioneers ! and My Ántonia , feature families homesteading on the Great Plains . Oscar Micheaux 's novel , The Homesteader : a Novel ( 1917 ) , is a
semi-autobiographical story of an African American homesteader in South Dakota shortly after the turn of the 20th century .
</item 3>

<item 4>
Westward Expansion Trails
Regardless of the trail used , the journey was often slow and arduous , fraught with risks from infectious diseases , dehydration , malnutrition , injury , and
harsh weather , with as many as one in ten travelers dying along the way , usually as a result of disease . The history of these trails and the pioneers who
traveled them have since become deeply embedded in the culture and folklore of the United States as some of the most significant influences to shape the content
and character of the nation . The remains of many trail ruts can still be observed in various locations throughout the American West . Travelers may loosely
follow various routes of the emigrant trails on modern highways through the use of byway signs across the western states . Contents ( hide ) 1 Trail choices 2
Santa Fe Trail 3 Old Spanish Trail 4 Oregon Trail 5 California Trail 6 Mormon Trail 7 Southern Emigrant Trail 8 See also 9 References Trail choices ( edit )
Travelers across what became the Western United States in the 19th century had the choice of several routes . Some of the earliest were those of the Mexicans in
the southwest . American trade with Northern Mexico created the Santa Fe Trail between St.
</item 4>

<item 5>
Westward Expansion Trails
From their labors arose the State of Deseret , later to become the Utah Territory , and finally the State of Utah . The Mormon pioneers shared similar
experiences with others traveling west : the drudgery of walking hundreds of miles , suffocating dust , violent thunderstorms , mud , temperature extremes , bad
water , poor forage , sickness , and death . They recorded their experiences in journals , diaries , and letters . The Mormons , however , were a unique part of
this migration . Their move to the Valley of the Great Salt Lake was a response to their violent expulsion from Missouri and Illinois . As it was also motivated
by a desire to maintain a religious and cultural identity it was necessary to find an isolated area where they could permanently settle and practice their
religion in peace . Southern Emigrant Trail ( edit ) Main article : Southern Emigrant Trail The Southern Emigrant Trail was a major land route for immigration
into California from the eastern United States that followed the Santa Fe Trail to New Mexico during the California Gold Rush .
</item 5>

<item 6>
Westward Expansion Trails
From their confluence there the combined trails followed in succession the Platte , North Platte , and Sweetwater rivers westward across the full widths of
Nebraska and Wyoming , and crossed the continental divide south of the Wind River Range through South Pass in southwestern Wyoming . The most common vehicle for
Oregon and California - bound settlers was a covered wagon pulled by a team of oxen or mules ( which were greatly preferred for their endurance and strength
over horses ) in the dry semi-arid terrain common to the high plains in the heat of summer . In later years , following the advice of Brigham Young , many
Mormon emigrants made the crossing to Utah with handcarts . For all emigrants , the scarcity of potable water and fuel for fires was a common brutal challenge
on the trip , which was exacerbated by the wide ranging temperature changes common to the mountain highlands and high plains where a daylight reading in the
eighties or nineties can drop precipitously to a frigid seeming nighttime temperature in the low 40s . In many treeless areas , buffalo chips were the most
common source of fuel .
</item 6>

<item 7>
Westward Expansion Trails
During the twenty - five years 1841 -- 1866 , 250,000 to 650,000 people `` pulled up stakes , '' and headed west along these trails . About one - third
immigrated to Oregon , one - third to California and one - third to Utah , Colorado , and Montana . Although it is often stated that the Northern trails began
in certain cities on the Missouri River , emigrants following any of the three trails typically left from one of three `` jumping off '' points on the Missouri
's steamboat serviced river ports : Independence , Missouri or Saint Joseph , Missouri , or Council Bluffs , Iowa . ( Once known as Kanesville , Iowa until 1852
; after river dredging in the early 1850s , the latter town at the Missouri - Platte confluence became the most common departure point since it was close in
proximity to the River Platte -- along which the eastern trails ascend to South Pass above Fort Laramie. ) The trails from these cities ( and several others )
converged in the mostly empty flatlands of central Nebraska near present - day Kearney , in the vicinity of Fort Kearney .
</item 7>

<item 8>
Migration in China
Secondly , migration to distant cities for work was not an option for most rural workers of previous generations . Migration created many opportunities for both
women and men to extricate themselves from their current rural status and create a new name for themselves and their family . Thirdly , migration enabled the
rural youth to become wage earners , consumers and city - dwellers which allowed them to become more globalized and mobile than they would have within their own
respective villages . While the urbanization of Chinese workers provides them with more opportunity , it also can constrain them , as migrant workers ,
specifically females , typically make lower wages and are viewed as replaceable labor . A population density map . The eastern , coastal provinces are much more
densely populated than the western interior because of the opportunities available to migrants . Surplus labor ( edit ) Labor surplus in rural areas is often
regarded as one of the factors of internal migration in China . Central to this theory is that surplus rural labor provides a needed work force for industrial
growth in urban areas On one hand , the Household - responsibility system ( HRS ) established during Chinese economic reform was productive and generated
surplus labor in rural areas .
</item 8>

<item 9>
Homestead Acts
Any adult who had never taken up arms against the U.S. government could apply . Women and immigrants who had applied for citizenship were eligible . The 1866
Act explicitly included black Americans and encouraged them to participate , but rampant discrimination slowed black gains . Historian Michael Lanza argues that
while the 1866 law pack was not as beneficial as it might have been , it was part of the reason that by 1900 one fourth of all Southern black farmers owned
their own farms . Several additional laws were enacted in the latter half of the 19th and early 20th centuries . The Southern Homestead Act of 1866 sought to
address land ownership inequalities in the south during Reconstruction . The Timber Culture Act of 1873 granted land to a claimant who was required to plant
trees -- the tract could be added to an existing homestead claim and had no residency requirement . The Kinkaid Amendment of 1904 granted a full section ( 640
acres ) to new homesteaders settling in western Nebraska .
</item 9>

<item 10>
Homestead Acts
The law ( and those following it ) required a three - step procedure : file an application , improve the land , and file for deed of title . Any citizen who had
never taken up arms against the U.S. government ( including freed slaves after the fourteenth amendment ) and was at least 21 years old or the head of a
household , could file an application to claim a federal land grant . The occupant had to reside on the land for five years , and show evidence of having made
improvements . Southern Homestead Act of 1866 ( edit ) Main article : Southern Homestead Act of 1866 Enacted to allow poor tenant farmers and sharecroppers in
the south become land owners in the southern United States during Reconstruction . It was not very successful , as even the low prices and fees were often too
much for the applicants to afford . Timber Culture Act of 1873 ( edit ) Main article : Timber Culture Act The Timber Culture Act granted up to 160 acres of land
to a homesteader who would plant at least 40 acres of trees over a period of several years .
</item 10>

<item 11>
Homestead Acts
Jump up ^ Whaples , Robert ( March 1995 ) . `` Where Is There Consensus Among American Economic Historians ? The Results of a Survey on Forty Propositions '' (
PDF ) . The Journal of Economic History . Cambridge University Press . 55 ( 1 ) : 144 , 145 . doi : 10.1017 / S0022050700040602 . JSTOR 2123771 -- via JSTOR . (
Registration required ( help ) ) . Jump up ^ The Free Grants and Homestead Act of 1868 , S.O. 1868 , c. 8 Jump up ^ The Public Lands Act of 1860 , S.C. 1860 ,
c. 2 Jump up ^ The Rainy River Free Grants and Homestead Act , 1886 , S.O. 1886 , c. 7 Jump up ^ The Public Lands Act , S.O. 1913 , c. 6 , Part II Jump up ^ The
Public Lands Amendment Act , 1948 , S.O. 1948 , c. 72 , s .
</item 11>

<item 12>
Homestead Acts
The Free Soil Party of 1848 -- 52 , and the new Republican Party after 1854 , demanded that the new lands opening up in the west be made available to
independent farmers , rather than wealthy planters who would develop it with the use of slaves forcing the yeomen farmers onto marginal lands . Southern
Democrats had continually fought ( and defeated ) previous homestead law proposals , as they feared free land would attract European immigrants and poor
Southern whites to the west . After the South seceded and their delegates left Congress in 1861 , the Republicans and other supporters from the upper South
passed a homestead act . The intent of the first Homestead Act , passed in 1862 , was to liberalize the homesteading requirements of the Preemption Act of 1841
. Its leading advocates were Andrew Johnson , George Henry Evans and Horace Greeley . The homestead was an area of public land in the West ( usually 160 acres
or 65 ha ) granted to any US citizen willing to settle on and farm the land for at least five years .
</item 12>

<item 13>
Westward Expansion Trails
It was the only practical way for settlers in wagons without tools , livestock , or supplies to cross the mountains and usually thought critical to the
colonization of the American West . Some of the first to travel the Oregon Trail were Christian missionaries , members of the Methodist Episcopal Church who
established the Methodist Mission in 1834 . Even though they did n't make many converts , they were impressed by the short amount of time needed to reach the
Pacific Coast . Rumors about how the sun always shone there and wheat grew as tall as a man attracted American settlers . American settlers began following the
trail in 1841 , with the first recorded colonist wagon traingroup being the 1843 `` Great Migration '' of about 900 colonists , led by Marcus Whitman . The
Provisional Government of Oregon was established by such colonists in 1843 , generally limited to the Willamette Valley . The Oregon Treaty of 1846 divided the
Oregon Country between Great Britain and the United States , mostly along the 49th parallel . The Territory of Oregon was established shortly afterwards , in
1848 , and over 12,000 American settlers made the journey there during the decade .
</item 13>

<item 14>
Homestead Acts
Homestead Acts - wikipedia Homestead Acts Jump to : navigation , search Not to be confused with Homesteading . Norwegian settlers in 1898 North Dakota in front
of their homestead , a sod hut The Homestead Acts were several United States federal laws that gave an applicant ownership of land , typically called a ``
homestead , '' at no cost . In all , more than 270 million acres of public land , or nearly 10 % of the total area of the U.S. , was given away free to 1.6
million homesteaders ; most of the homesteads were west of the Mississippi River . An extension of the Homestead Principle in law , the Homestead Acts were an
expression of the `` Free Soil '' policy of Northerners who wanted individual farmers to own and operate their own farms , as opposed to Southern slave - owners
who wanted to buy up large tracts of land and use slave labor , thereby shutting out free white men . The first of the acts , the Homestead Act of 1862 , opened
up millions of acres . Any adult who had never taken up arms against the U.S. government could apply .
</item 14>

<item 15>
Homestead Acts
The Homestead Act of 1860 did pass in Congress , but it was vetoed by President James Buchanan , a Democrat . After the Southern states seceded from the Union
in 1861 ( and their representatives had left Congress ) , the bill passed and was signed into law by President Abraham Lincoln ( May 20 , 1862 ) . Daniel
Freeman became the first person to file a claim under the new act . Between 1862 and 1934 , the federal government granted 1.6 million homesteads and
distributed 270,000,000 acres ( 420,000 sq mi ) of federal land for private ownership . This was a total of 10 % of all land in the United States . Homesteading
was discontinued in 1976 , except in Alaska , where it continued until 1986 . About 40 % of the applicants who started the process were able to complete it and
obtain title to their homesteaded land .
</item 15>

<item 16>
Westward Expansion Trails
Up to 50,000 people , or one - tenth of the emigrants who attempted the crossing continent , died during the trip , most from infectious disease such as cholera
, spread by poor sanitation : with thousands traveling along or near the same watercourses each summer , downstream travelers were susceptible to ingesting
upstream wastewater including bodily waste . Hostile confrontations with Native Americans , although often feared by the emigrants , were comparatively rare ,
prior to the American Civil War . Most emigrants traveled in large parties or `` trains '' of up to several hundred wagons led by a wagon master . In 1859 the
government published a guidebook written by Captain Randolph B. Marcy , called The Prairie Traveler , in order to help emigrants prepare for the journey. >
Santa Fe Trail ( edit ) Main article : Santa Fe Trail The Santa Fe Trail was a 19th - century transportation route through central North America that connected
Independence , Missouri with Santa Fe , New Mexico . Pioneered in 1821 by William Becknell , it served as a vital commercial highway until the introduction of
the railroad to Santa Fe in 1880 .
</item 16>

<item 17>
Westward Expansion Trails
Westward expansion trails - wikipedia Westward expansion trails Jump to : navigation , search This article needs additional citations for verification . Please
help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( March 2013 ) ( Learn how and when to
remove this template message ) In the American Old West , overland trails were popular means of travel used by pioneers and immigrants throughout the 19th
century and especially between 1830 and 1870 as an alternative to sea and railroad transport . These immigrants began to settle various regions of North America
west of the Great Plains as part of the mass overland migrations of the mid-19th century . Settlers emigrating from the eastern United States were spurred by
various motives , among them religious persecution , economic incentives , and the prospect of new wealth and new freedoms in what was then a largely unspoiled
and unregulated country . By the 1840s , several popular and well - established routes had been blazed through the continental interior to destinations in the
far west , including the Oregon Trail , California Trail , and Mormon Trail .
</item 17>

<item 18>
Homestead Acts
The federal government charged royalties for extraction of these resources from public lands . On the other hand , homesteading schemes were generally pointless
for land containing `` locatable minerals , '' such as gold and silver , which could be controlled through mining claims under the Mining Act of 1872 , for
which the federal government did not charge royalties . The government developed no systematic method to evaluate claims under the homestead acts . Land offices
relied on affidavits from witnesses that the claimant had lived on the land for the required period of time and made the required improvements . In practice ,
some of these witnesses were bribed or otherwise colluded with the claimant . Although not necessarily fraud , it was common practice for the eligible children
of a large family to claim nearby land as soon as possible . After a few generations , a family could build up a sizable estate . The homesteads were criticized
as too small for the environmental conditions on the Great Plains ; a homesteader using 19th - century animal - powered tilling and harvesting could not have
cultivated the 1500 acres later recommended for dry land farming .
</item 18>

<item 19>
Westward Expansion Trails
After the end of the Mexican -- American War in 1849 , vast new American conquests again enticed mass immigration . Legislation like the Donation Land Claim Act
and significant events like the California Gold Rush further lured colonists to travel overland to the west . Two major wagon - based transportation networks ,
one typically starting in Missouri and the other in the Mexican province of Santa Fe de Nuevo México , served the majority of migrants during the era of
westward expansion . Three of the Missouri - based routes -- the Oregon , Mormon , and California Trails -- were collectively known as the Emigrant Trails .
Historians have estimated at least 500,000 emigrants used these three trails between 1843 and 1869 , and despite growing competition from transcontinental
railroads , some use even continued into the early 20th century . The major southern routes were the Santa Fe Trail , the Southern Emigrant Trail , and the Old
Spanish Trail , as well as its wagon road successor the Mormon Road , a southern spur of the California Trail used in the winter that also made use of the
western half of the Old Spanish Trail .
</item 19>

<item 20>
Homestead Acts
History ( edit ) Donation land claim Act of 1850 ( edit ) Main article : Donation Land Claim Act The Donation Land Claim Act allowed settlers to claim land in
the Oregon Territory , then including the modern states of Washington , Oregon , Idaho and parts of Wyoming . Settlers were able to claim 320 or 640 acres of
land for free between 1850 and 1854 , and then at a cost of $1.25 per acres until the law expired in 1855 . Homestead Act of 1862 ( edit ) Certificate of
homestead in Nebraska given under the Homestead Act , 1862 Wikisource has original text related to this article : Homestead Act ( 1862 ) The `` yeoman farmer ''
ideal of Jeffersonian democracy was still a powerful influence in American politics during the 1840 -- 1850s , with many politicians believing a homestead act
would help increase the number of `` virtuous yeomen '' .
</item 20>
=== END ITEM id=a7512f9d50fb1db7 ===

=== ITEM id=ebd57e4e70007de4 ===
Gold sentences and facts:
Sentence 0: Place Actor / Actress Episodes Finals Total score ( 175 ) 3 - 4 5 - 6 7 - 8 9 - 10 11 - 12 13 - 14 15 - 16 17 - 18 19 - 20 21 - 22 23 - 24 25 - 26 Aman Gandotra 8 12 14 14 7 + 3 = 10 9 + 3 = 12 10 + 3 = 13 10 + 4 = 14 10 + 5 = 15 10 + 5 = 15 10 + 4 = 14 Winner 141 Natasha Bharadwaj 9 18 14 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 Winner 166 2 / 3 Finalists Aashish Mehrotra 8 16 18 20 8 + 4 = 12 10 + 4 = 14 8 + 4 = 12 10 + 4 = 14 10 + 5 = 15 8 + 5 = 13 10 + 4 = 14 Runner up 156 Shruti Sharma 9 18 19 18 10 + 5 = 15 10 + 4 = 14 10 + 4 = 14 10 + 4 = 14 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 Runner up 166 Harshvardhan Deo NOT IN COMPETITION Debut 8 + 4 = 12 10 + 4 = 14 10 + 4 = 14 10 + 4 = 14 Runner up 54 Naina Singh 7 15 15 18 10 + 4 = 14 7 + 3 = 10 8 + 4 = 12 10 + 4 = 14 8 + 5 = 13 10 + 5 = 15 10 + 4 = 14 Runner up 147 Semifinalists Ansh Bagri 10 19 18 17 10 + 4 = 14 7 + 4 = 11 8 + 4 = 12 8 + 4 = 12 10 + 5 = 15 10 + 5 = 15 8 + 4 = 12 ELIMINATED 155 Lekha Prajapati 7 16 16 16 8 + 4 = 12 8 + 4 = 12 8 + 4 = 12 9 + 4 = 13 10 + 4 = 14 10 + 5 = 15 10 + 4 = 14 ELIMINATED 147 5 Shariq Nanda 9 16 14 14 10 + 3 = 13 8 + 4 = 12 8 + 3 = 11 10 + 4 = 14 8 + 5 = 13 ELIMINATED 116 Elisha Mayor NOT IN COMPETITION Debut 8 + 4 = 12 8 + 5 = 13 ELIMINATED 25 6 Tapan Singh NOT IN COMPETITION Debut 6 + 3 = 9 ELIMINATED 9 Simran Choudhary NOT IN COMPETITION Debut 8 + 4 = 12 ELIMINATED 12 7 Karan Taluja 7 17 16 16 6 + 3 = 9 8 + 4 = 12 6 + 3 = 9 ELIMINATED 86 Angela Krislinzki 9 18 20 16 8 + 5 = 13 6 + 3 = 9 6 + 3 = 9 ELIMINATED 97 8 Ahmed Masih 8 14 16 18 6 + 3 = 9 6 + 4 = 10 ELIMINATED 75 Kanikka Kapur 10 19 19 19 6 + 3 = 9 6 + 3 = 9 ELIMINATED 97 9 Harshvardhan Ahlawat 7 14 12 13 6 + 3 = 9 ELIMINATED 55 Pranati Rai Prakash 7 13 17 14 6 + 3 = 9 ELIMINATED 60 10 Jash Bahl 10 14 12 ELIMINATED 36 Heli Vyas 6 12 12 ELIMINATED 30 11 Shivank Chaudhary 6 12 ELIMINATED 18 Sahiba Bhasin 7 12 ELIMINATED 19 12 Karanraj Sharma 6 ELIMINATED 6 Laveena Keswani 6 ELIMINATED 6
  Fact 0.0: The table is headed Place, Actor / Actress, Episodes, Finals, and Total score (175), with round columns labeled 3-4 through 25-26.
  Fact 0.1: Aman Gandotra's total score is 141 and he is a Winner.
  Fact 0.2: Natasha Bharadwaj's total score is 166 and she is a Winner.
  Fact 0.3: Aashish Mehrotra is a Finalist with a Runner up placement and a total score of 156.
  Fact 0.4: Shruti Sharma is a Finalist with a Runner up placement and a total score of 166.
  Fact 0.5: Harshvardhan Deo was not in the competition and made a Debut, with a Runner up placement and a total score of 54.
  Fact 0.6: Naina Singh is a Finalist with a Runner up placement and a total score of 147.
  Fact 0.7: Ansh Bagri is a Semifinalist who was ELIMINATED with a total score of 155.
  Fact 0.8: Lekha Prajapati is a Semifinalist who was ELIMINATED with a total score of 147.
  Fact 0.9: Shariq Nanda was ELIMINATED with a total score of 116.
  Fact 0.10: Elisha Mayor was not in the competition, made a Debut, was ELIMINATED, and has a total score of 25.
  Fact 0.11: Tapan Singh was not in the competition, made a Debut, was ELIMINATED, and has a total score of 9.
  Fact 0.12: Simran Choudhary was not in the competition, made a Debut, was ELIMINATED, and has a total score of 12.
  Fact 0.13: Karan Taluja was ELIMINATED with a total score of 86.
  Fact 0.14: Angela Krislinzki was ELIMINATED with a total score of 97.
  Fact 0.15: Ahmed Masih was ELIMINATED with a total score of 75.
  Fact 0.16: Kanikka Kapur was ELIMINATED with a total score of 97.
  Fact 0.17: Harshvardhan Ahlawat was ELIMINATED with a total score of 55.
  Fact 0.18: Pranati Rai Prakash was ELIMINATED with a total score of 60.
  Fact 0.19: Jash Bahl was ELIMINATED with a total score of 36.
  Fact 0.20: Heli Vyas was ELIMINATED with a total score of 30.
  Fact 0.21: Shivank Chaudhary was ELIMINATED with a total score of 18.
  Fact 0.22: Sahiba Bhasin was ELIMINATED with a total score of 19.
  Fact 0.23: Karanraj Sharma was ELIMINATED with a total score of 6.
  Fact 0.24: Laveena Keswani was ELIMINATED with a total score of 6.
Sentence 1: India 's Next Superstars is a talent - searcher Indian reality show , which premiered on Star Plus and is streamed on Hotstar . Karan Johar and Rohit Shetty are the judges for the show . Aman Gandotra and Natasha Bharadwaj are declared winners of 2018 season , alongside Shruti Sharma who won a ' Special Mention ' award . Runners up in the male category were Aashish Mehrotra and Harshvardhan Deo and in the female category were Naina Singh and Shruti Sharma .
  Fact 1.0: India's Next Superstars is an Indian talent-searcher reality show.
  Fact 1.1: India's Next Superstars premiered on Star Plus.
  Fact 1.2: India's Next Superstars is streamed on Hotstar.
  Fact 1.3: Karan Johar and Rohit Shetty are the judges for India's Next Superstars.
  Fact 1.4: Aman Gandotra and Natasha Bharadwaj are declared winners of the 2018 season.
  Fact 1.5: Shruti Sharma is declared a winner of the 2018 season alongside Aman Gandotra and Natasha Bharadwaj.
  Fact 1.6: Shruti Sharma won a 'Special Mention' award.
  Fact 1.7: Aashish Mehrotra and Harshvardhan Deo were the runners up in the male category.
  Fact 1.8: Naina Singh and Shruti Sharma were the runners up in the female category.

Retrieved items:
<item 1>
India's Next Superstars
The fourth act of the evening had the strong message of inter-caste marriages , and how they are perceived in India . Delhi 's baby doll Kapur played the role
of a Muslim girl , and Vali that of a Hindu boy . Both of them were in love ; however , their families did not approve of it . The soulful performance moved the
audience and judges alike and Johar stated that it 's difficult to give comments immediately after such intense acts . Vali scored fourteen and Kapur scored a
high nineteen . The hosts played a weird game of ' ' yes / no ' ' with the judges and special guest Ranaut and Johar confessed that he has stolen toiletries
from hotel rooms . He also confessed that once he had stolen a pillow too . Ranaut was asked about her plans of marriage to which she stated that everyone will
get to know about it , as everything about her personal life comes up on the newspapers . Ranaut left the contestants with some motivating words , and stated
that she would like to meet them again soon . Choudhary and Bhasin were eliminated from the academy .
</item 1>

<item 2>
India's Next Superstars
Episode 25 This episode was aired on 07 Apr 2018 ( Saturday ) . The format of this episode was changed a bit . The contestants were scored on a forty pointer
scale ( ten marks for acting and ten marks for dancing by each judge ) and the scores were put in a secret ballot to be revealed at the end of the show . Shetty
declared that along with the movie contract with Dharma Productions , the contestants will win a cash prize of ten lakh rupees each and a gift hamper from close
up . Also the contestants will have to perform today along with an established actor in the industry . The trophy for the contest was presented to the audience
and Johar talked about the importance of the first award . He talked about the special bond he shares with his first filmfare award . There were audio visual
clippings shown in the background where the contestants talked about their first day in the academy , and how they are feeling now while leaving it . They
talked about the rehearsals , the friendship they shared , the fights they had and all other nostalgic moments .
</item 2>

<item 3>
India's Next Superstars
14 14 7 + 3 = 10 9 + 3 = 12 10 + 3 = 13 10 + 4 = 14 10 + 5 = 15 10 + 5 = 15 10 + 4 = 14 Winner 141 Natasha Bharadwaj 9 18 14 15 10 + 5 = 15 10 + 5 = 15 10 + 5 =
15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 10 + 5 = 15 Winner 166 2 / 3 Finalists Aashish Mehrotra 8 16 18 20 8 + 4 = 12 10 + 4 = 14 8 + 4 = 12 10 + 4 = 14 10 + 5 =
15 8 + 5 = 13 10 + 4 = 14 Runner up 156 Shruti Sharma 9 18 19 18 10 + 5 = 15 10 + 4 = 14 10 + 4 =
</item 3>

<item 4>
India's Next Superstars
Contents ( hide ) 1 Concept 2 Contestants 3 Guest appearance 4 Scoring chart 5 Synopsis of Episodes 6 Lights Camera Superstar cocktails 7 Superstars Ki
Paathshaala 8 References 9 External links Concept ( edit ) The new talent hunt show of Karan Johar and Rohit Shetty is concerned , ten males and ten females
will be living under one roof , and every day they will be assigned for tasks and will be judged on the basis of their performances . Additionally , two more
males and females , will join the competition as Wild - Cards . The two winners will be rewarded with a three - film deal with Dharma Productions house .
Contestants ( edit ) BOYS Names Notes Aashish Mehrotra RUNNER UP Ahmed Masih ELIMINATED ON 25 FEBRUARY 2018 Aman Gandotra WINNER Ansh Bagri SEMIFINALIST ;
</item 4>

<item 5>
India's Next Superstars
They asked quite a few questions to the renowned directors pointing out the flaws in their films . The contestants entered the show dancing on the popular song
' ' Swag se karenge sabka swagat ' ' from Tiger Zinda Hai along with the participant kids . In the first act of the evening , Gandotra played the role of Salim
Jahangir , and Bharadwaj played the role of Anarkali . The child actor Kartikey Raj played the role of Salim 's father Akbar . The comic timing of all the
actors made the act great and the dance ' ' chod chad ke apne Salim ki gali , anarkali disco chali ' ' added extra fun to the act . Shetty was very happy with
the performance and stated that Gandotra involved the rest of the contestants and audience in this act . Both the judges agreed that he was the heart of the act
. Gandotra scored a high nine and Bharadwaj scored perfect ten . The second act the evening was presented by Taluja and Prajapati and the child actor who
supported them was Twinkle Sharma .
</item 5>

<item 6>
India's Next Superstars
India 's next Superstars - Wikipedia India 's next Superstars Jump to : navigation , search This article may require copy editing for MOS issues (
Capitalization , bold , etc . ) . You can assist by editing it . ( April 2018 ) ( Learn how and when to remove this template message ) India 's Next Superstars
Genre Reality Based on Acting Presented by Rithvik Dhanjani Karan Wahi Judges INS Judges : Rohit Shetty Karan Johar INS Pathshala Judges : Mukesh Chhabra Mahesh
Bhatt Country of origin India No. of seasons No.
</item 6>

<item 7>
India's Next Superstars
Gandotra was impressed with the wigs and the earrings which were given to them along with the costumes to make their acts look perfect . References ( edit )
Jump up ^ `` Karan Johar , Rohit Shetty to judge a new talent show '' . DNA . Chaya Unnikrishnan . Retrieved November 3 , 2017 . Jump up ^ `` Masaba Gupta
designs Karan Johar 's outfits for India 's Next Superstars '' . Firstpost . IANS . Retrieved November 16 , 2017 . Jump up ^ `` Exclusive Aman Gandotra ,
Natasha Bharadwaj and Shruti Sharma were declared winners of India 's Next Superstars '' . The Indian Express . 2018 - 04 - 07 . Retrieved 2018 - 04 - 08 .
</item 7>

<item 8>
India's Next Superstars
Ace director and producer Karan Johar along with Rohit Shetty who is known for directing blockbuster movies started the show with a bang . The hosts of the show
were two popular faces of the entertainment industry Karan Wahi and Rithvik Dhanjani . Priyanka enters the stage citing a short poem ( Shayari ) Urdu Poetry --
' ' Jo desh ka guroor ban jaye , andhere mein noor ban jaye , jiski kasmein khakar mar mite janta , wohi hota hai ek asli superstar . ' ' It can be translated
as - ' ' Anyone who aspires to be a superstar becomes a pride of the nation and a shining light in the darkness . S / he reaches a stage of respect when the
common man starts worshipping him / her . ' ' And then she performed a sizzling number ' ' Desi Girl ' ' from her super hit movie Dostana . She lovingly tells
that Karan Johar 's Dharma ( religion ) and Karma ( work ) , both are films , and Rohit Shetty 's name has ' ' hit ' ' hidden in it .
</item 8>

<item 9>
India's Next Superstars
of seasons No. of episodes INS : 25 ( as of 7 April 2018 ) INS Pathshala : 60 ( as of 6 April 2018 ) Production Running time 1 hr 30 mins Production company ( s
) Dharma Productions Endemol Shine India Distributor Star India Release Original network STAR Plus Picture format 720p SDTV 1080p HDTV Original release 13
January ( 2018 - 01 - 13 ) -- 8 April 2018 External links Hotstar India 's Next Superstars is a talent - searcher Indian reality show , which premiered on Star
Plus and is streamed on Hotstar . Karan Johar and Rohit Shetty are the judges for the show . Aman Gandotra and Natasha Bharadwaj are declared winners of 2018
season , alongside Shruti Sharma who won a ' Special Mention ' award . Runners up in the male category were Aashish Mehrotra and Harshvardhan Deo and in the
female category were Naina Singh and Shruti Sharma .
</item 9>

<item 10>
India's Next Superstars
Quizzing in India Sell Me the Answer Thatt Antha Heli Singing Airtel Super Singer Airtel Super Singer Junior Fame Gurukul Idea Star Singer Indian Idol Sa Re Ga
Ma Pa ( Sa Re Ga Ma Pa L'il Champs ) Voice of India Lip Sing Battle Sports Box Cricket League BCL Punjab Zee 20 Cricket League Others Bigg Boss Bigg Boss Bangla
Bigg Boss Tamil Bigg Boss Kannada Bigg Boss Telugu Biggest Loser Jeetega India 's Got Talent Lead India Malayalee House National Bingo Night Sacch Ka Saamna
Defunct Ad Mad Show Antakshari -- The Great Challenge Baazi Kiski Biggest Loser Jeetega Boogie Woogie Champions of the World Dance Premier League Deal Ya No
Deal Fame X Idea Star Singer India 's Magic Star Iss Jungle Se Mujhe Bachao Jo Jeeta Wohi Super Star Junoon Lead India Mastermind India Perfect Bride National
Bingo Night Sawaal Dus Crore Ka Swayamwar Titan Antakshari Zee Cinestars Zor Ka Jhatka Retrieved from `` https://en.wikipedia.org/w/index.
</item 10>
=== END ITEM id=ebd57e4e70007de4 ===
